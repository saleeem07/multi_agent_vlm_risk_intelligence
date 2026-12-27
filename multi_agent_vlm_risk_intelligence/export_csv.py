import json, os
import pandas as pd

data_dir = "C:/Users/Lenovo/.gemini/antigravity/scratch/multi_agent_vlm_risk_intelligence/data"

# 1. Explanation dataset -> CSV
with open(os.path.join(data_dir, "explanation_instruction_dataset.json"), "r", encoding="utf-8") as f:
    expl_data = json.load(f)
df_expl = pd.DataFrame(expl_data)
df_expl.to_csv(os.path.join(data_dir, "explanation_instruction_dataset.csv"), index=False)

# 2. Perception dataset -> CSV
with open(os.path.join(data_dir, "bdd100k_perception.json"), "r", encoding="utf-8") as f:
    bdd_data = json.load(f)
df_bdd = pd.DataFrame(bdd_data.get("frames", []))
if "objects" in df_bdd.columns:
    df_bdd["num_objects"] = df_bdd["objects"].apply(lambda x: len(x) if isinstance(x, list) else 0)
    cols = [c for c in ["frame_id", "road_type", "weather", "lighting", "caption", "num_objects"] if c in df_bdd.columns]
    df_bdd[cols].to_csv(os.path.join(data_dir, "bdd100k_perception.csv"), index=False)

# 3. Risk dataset -> CSV
with open(os.path.join(data_dir, "nuscenes_sumo_risk_dataset.json"), "r", encoding="utf-8") as f:
    risk_data = json.load(f)

if "splits" in risk_data:
    all_seqs = risk_data["splits"].get("train", []) + risk_data["splits"].get("val", []) + risk_data["splits"].get("test", [])
else:
    all_seqs = risk_data.get("train", []) + risk_data.get("val", []) + risk_data.get("test", [])

df_risk = pd.DataFrame(all_seqs)
cols_risk = [c for c in ["sequence_id", "seq_id", "road_type", "is_hazardous", "is_hazard", "target_class"] if c in df_risk.columns]
df_risk[cols_risk].to_csv(os.path.join(data_dir, "nuscenes_sumo_risk_dataset.csv"), index=False)

print("[OK] Generated CSV versions of all datasets for Excel/Sheets!")