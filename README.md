# AV-RiskIQ: Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
# This is a group research project
TEAM MEMBER: 
1. FAHADULLAH SALIM (Group Leader)
1. NITIN SINGH
2. JATIN

<p align="center">
  <strong>A research prototype for cooperative perception, autonomous-driving risk assessment, and V2X-assisted safety intelligence.</strong>
</p>

<p align="center">
  <a href="https://av-riskiq.streamlit.app/#proposed-multi-agent-framework">
    <img src="https://img.shields.io/badge/Live%20Demo-AV--RiskIQ-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live demo">
  </a>
  <a href="https://github.com/saleeem07/multi_agent_vlm_risk_intelligence">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub repository">
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

**Live application:** [https://av-riskiq.streamlit.app/](https://av-riskiq.streamlit.app/#proposed-multi-agent-framework)

---

## Overview

**AV-RiskIQ** is an interactive research demonstrator for a multi-agent Vision-Language AI framework focused on autonomous transportation risk intelligence. It brings together perception, scene context, vehicle-to-everything (V2X) communication, risk assessment, and natural-language explanations in a unified Streamlit cockpit.

The dashboard is designed to make the research concepts inspectable: users can explore simulated driving situations, vary environmental and vehicle parameters, examine safety outcomes, inspect benchmark results, and study the contribution and computational footprint of individual agents.

> **Research prototype notice:** AV-RiskIQ is an experimental/research visualization and simulation. It is not a certified Advanced Driver Assistance System (ADAS), an autonomous-driving controller, or a substitute for a qualified safety system. Do not connect it to or rely on it for real-vehicle operation.

## Live Demo

Explore the hosted application:

**[Launch AV-RiskIQ on Streamlit Community Cloud](https://av-riskiq.streamlit.app/#proposed-multi-agent-framework)**

The live demo presents the interactive cockpit and research-oriented views. Availability and performance depend on the hosting environment and its resource limits.

## Key Capabilities

### 1. Live 10 Hz Cockpit & BEV Radar
- Interactive driving-cockpit view with vehicle and hazard context.
- Bird's-eye-view (BEV) radar-style visualization.
- Controls for the driving loop, vehicle ignition, and agent telemetry.
- Configurable weather/sensor-degradation scenarios.

### 2. Counterfactual Physics & Safety Lab
- Explore braking and stopping-distance behavior under different input conditions.
- Adjust parameters such as vehicle approach speed, road-surface friction, and initial distance.
- Compare safety outcomes for different reaction-time assumptions and system configurations.

### 3. Low-Power Sentry & Wake-on-Radio
- Research view for parked-vehicle monitoring.
- Demonstrates a V2X-triggered wake-up and alert workflow.
- Visualizes example warning and event-recording responses.

### 4. Research Benchmarks
- Benchmark tables and performance visualizations.
- Reproduction-oriented views for the paper's reported evaluation results.
- Includes the benchmark and plotting workflows in the codebase.

### 5. Agent Ablation & Latency Lab
- Inspect the effect of removing selected agents from the framework.
- Review per-agent latency and memory-footprint figures presented by the research prototype.

### 6. Paper Qualitative Case Study
- Explore the qualitative case-study view exposed in the dashboard navigation.

## Multi-Agent Architecture

The project is organized around cooperating modules:

| Agent / module | Responsibility |
|---|---|
| **Perception Agent** | Object localization and vision-language scene description. The project documentation describes a YOLOv8-based localization component and a BLIP-2-style captioning head. |
| **Context Agent** | Builds a dynamic scene graph to represent relationships between road users and scene elements, such as approaching, occluded-by, yielding-to, and crossing. |
| **V2X Communication Agent** | Handles Basic Safety Message (BSM) / Signal Phase and Timing (SPaT) message inputs and state estimation using a weighted Kalman-filter workflow. |
| **Risk Assessment Agent** | Combines visual and trajectory/context features to estimate hazard or collision risk. |
| **Explanation Agent** | Produces grounded natural-language alerts and recommendations from the risk-assessment context. |
| **V2X Security Agent** | Supports the prototype's V2X security / spoofing demonstration workflow. |

The Streamlit interface exposes controls for enabling or disabling selected components, including V2X communication and the context scene graph, and for demonstrating a simulated malicious V2X message scenario.

## Research Results

The repository's research documentation reports the following headline results for the proposed framework:

| Metric | Reported result |
|---|---:|
| mAP@0.5 | 89.2% |
| Recall | 90.7% |
| Risk classification accuracy | 92.3% |
| End-to-end pipeline latency | Approximately 103 ms |

The dashboard also displays an enhanced cross-modal-attention comparison, including a reported 94.6% risk-accuracy result and 91.2% mAP@0.5 in its benchmark view.

**Interpretation note:** These values are reported by the project/paper materials and are included here to describe the research prototype. They should not be interpreted as independently validated, production-grade, or real-world road-safety guarantees. Hardware, data, evaluation protocol, and runtime configuration affect reproducibility.

## Repository Structure

The GitHub repository contains the project inside a nested `multi_agent_vlm_risk_intelligence/` directory:

```text
multi_agent_vlm_risk_intelligence/
├── .gitignore
└── multi_agent_vlm_risk_intelligence/
    ├── app.py
    ├── README.md
    ├── requirements.txt
    ├── Multi_Agent_VLM_Risk_Intelligence.ipynb
    ├── train.py
    ├── run_experiments.py
    ├── export_csv.py
    ├── generate_colab_nb.py
    ├── run_cockpit.bat
    ├── checkpoints/
    ├── data/
    ├── output/
    └── src/
        ├── agents/
        ├── benchmark/
        ├── dataset/
        ├── training/
        └── visualization/
```

### Important directories

- `src/agents/` — perception, context, risk, explanation, V2X, and system coordination modules.
- `src/dataset/` — scenario generation, dataset construction, and data loading.
- `src/benchmark/` — evaluation and baseline comparison utilities.
- `src/training/` — model and training scripts.
- `src/visualization/` — plotting and visualization utilities.
- `data/` — project datasets and scenario data files.
- `checkpoints/` — saved model/checkpoint and training-metric artifacts.
- `output/` — generated figures and experiment outputs.

## Getting Started

### Prerequisites

- Python 3.x
- Git
- `pip`

A GPU is not required for every dashboard interaction, but training or heavier model workloads may require additional compute. The reported latency figures are associated with the hardware profile described in the research materials and should not be assumed on a hosted free tier.

### 1. Clone the repository

```bash
git clone https://github.com/saleeem07/multi_agent_vlm_risk_intelligence.git
cd multi_agent_vlm_risk_intelligence/multi_agent_vlm_risk_intelligence
```

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current requirements file lists:

- NumPy
- Matplotlib
- Pandas
- Streamlit
- Rich
- Tabulate
- PyTorch

### 4. Run the interactive dashboard

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) in the terminal. Open that URL in your browser.

### 5. Run the experiment workflow

The project README also provides a command-line experiment workflow:

```bash
python run_experiments.py
```

This workflow is documented as running the scenario evaluation and generating benchmark tables and figures. Review the script and its data requirements before running it on a new environment.

## Deploying the Streamlit App

The hosted demo is deployed using **Streamlit Community Cloud** and is connected to this GitHub repository.

For your own deployment:

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Connect your GitHub account and select this repository.
3. Select the `main` branch.
4. Set the main file path to:

   ```text
   multi_agent_vlm_risk_intelligence/app.py
   ```

5. Deploy the app.

The entrypoint is inside the nested project directory, so the path above is relative to the repository root.

## Technology Stack

- **Language:** Python
- **Interactive application:** Streamlit
- **Numerical computing:** NumPy
- **Data handling:** Pandas
- **Visualization:** Matplotlib
- **Modeling / tensor library:** PyTorch
- **Research workflow:** scenario generation, benchmark evaluation, ablation analysis, and latency reporting
- **Communication concept:** V2X / BSM / SPaT message handling

## Reproducibility Notes

- Use the dependency versions in `requirements.txt` as the starting point for environment setup.
- The experiment scripts, data files, and checkpoint artifacts are part of the repository; inspect their expected paths and formats before changing the project structure.
- Results can vary with Python/library versions, compute hardware, random seeds, and the exact evaluation setup.
- The hosted application may have lower CPU, memory, and execution-time limits than a local workstation or the research hardware profile.

## Limitations & Responsible Use

- This repository is a research prototype and demonstration, not a production automotive safety system.
- Dashboard scenarios and visualizations should be treated as experimental simulations unless a specific component is independently validated against real-world data.
- Reported benchmark values are research results, not guarantees of performance in unseen environments.
- V2X messages and spoofing scenarios are presented for research demonstration; do not use the prototype as a live vehicle communication or security system.
- Before any real-world use, the system would require rigorous validation, safety engineering, cybersecurity review, hardware-in-the-loop testing, and applicable regulatory assessment.

## Citation

If you use this project in academic work, please cite the associated research paper. The repository's existing project documentation lists the following paper authorship:

**Fahadullah Salim, Nitin Singh, Jitin Bist, and Jyoti (Supervisor)**  
Department of Computer Science and Engineering, Chandigarh University.

> Add the paper's final title, publication venue, year, DOI, or official preprint link here once those details are available.

## Contributing

Contributions, bug reports, and research discussions are welcome. Please open an issue describing the proposed change or the problem you encountered before submitting a major modification.
Team lead: FAHADULLAH SALIM (+91-9102514209)
Team member: 
1. Nitin Singh
2. Jatin

## Contact

For questions about the implementation or research prototype, open a discussion or issue in the [GitHub repository](https://github.com/saleeem07/multi_agent_vlm_risk_intelligence).

---

<p align="center">
  <strong>AV-RiskIQ — Cooperative Perception. Context-Aware Risk. Explainable Safety Intelligence.</strong>
</p>
