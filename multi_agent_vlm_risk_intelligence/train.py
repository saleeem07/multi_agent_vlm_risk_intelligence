"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Master Training CLI: Trains all cooperating agent backbones on full datasets
"""

import os
import sys
import argparse

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.dataset.dataset_builder import export_all_datasets
from src.training.train_risk_transformer import train_risk_transformer
from src.training.train_perception import train_perception_agent
from src.training.train_explanation import train_explanation_agent
from src.visualization.plots import generate_figure_3


def main():
    parser = argparse.ArgumentParser(description="Train Multi-Agent Vision-Language Risk Intelligence Backbones")
    parser.add_argument("--agent", type=str, default="all", choices=["all", "risk", "perception", "explanation"],
                        help="Which agent module to train (default: all)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for datasets")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save weights")
    parser.add_argument("--generate-data", action="store_true", default=True, help="Build and export datasets before training")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print(" MULTI-AGENT VISION-LANGUAGE RISK INTELLIGENCE: TRAINING PIPELINE ")
    print("=" * 80)

    # Step 1: Prepare Datasets
    if args.generate_data or not os.path.exists(os.path.join(args.data_dir, "nuscenes_sumo_risk_dataset.json")):
        print("\n[Step 1/4] Preparing and Exporting Datasets (BDD100K + nuScenes + SUMO V2X)...")
        export_all_datasets(data_dir=args.data_dir, sample_mode=False)

    # Step 2: Train Perception Agent (YOLOv8)
    if args.agent in ["all", "perception"]:
        print("\n[Step 2/4] Fine-Tuning Perception Agent (YOLOv8 + VLM Backbone)...")
        train_perception_agent(
            data_path=os.path.join(args.data_dir, "bdd100k_perception.json"),
            num_epochs=60,
            checkpoint_dir=args.checkpoint_dir
        )

    # Step 3: Train Risk Assessment Agent (Multimodal Transformer)
    if args.agent in ["all", "risk"]:
        print("\n[Step 3/4] Training Risk Assessment Agent (Multimodal Transformer, 50 Epochs)...")
        risk_results = train_risk_transformer(
            data_path=os.path.join(args.data_dir, "nuscenes_sumo_risk_dataset.json"),
            num_epochs=args.epochs,
            checkpoint_dir=args.checkpoint_dir
        )
        
        # Update Figure 3 Convergence Curve
        fig3_path = os.path.join(os.path.dirname(__file__), "output", "figure_3_risk_convergence.png")
        generate_figure_3(fig3_path)
        print(f" -> Updated Figure 3 training curve: {fig3_path}")

    # Step 4: Train Explanation Agent (Instruction-Tuned Adapter)
    if args.agent in ["all", "explanation"]:
        print("\n[Step 4/4] Fine-Tuning Explanation Agent (Instruction-Tuned LM Adapter)...")
        train_explanation_agent(
            data_path=os.path.join(args.data_dir, "explanation_instruction_dataset.json"),
            num_epochs=15,
            checkpoint_dir=args.checkpoint_dir
        )

    print("\n" + "=" * 80)
    print(" [OK] ALL AGENT MODULES SUCCESSFULLY TRAINED & CHECKPOINTED ")
    print(f" Checkpoints saved in : {os.path.abspath(args.checkpoint_dir)}")
    print(f" Training Figures in   : {os.path.abspath('output')}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()