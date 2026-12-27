"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
DataLoader & Benchmark Dataset Splits (70% Train, 15% Val, 15% Test)
"""

from typing import List, Dict, Any, Tuple
from .scenario_generator import ScenarioGenerator, DrivingScenario, ScenarioFrame


class BenchmarkDataset:
    """
    Manages benchmark driving scenarios partitioned into Training, Validation, and Test sets.
    """

    def __init__(self, scenarios: List[DrivingScenario]):
        self.scenarios = scenarios
        self.all_frames: List[ScenarioFrame] = []
        for s in scenarios:
            self.all_frames.extend(s.frames)

    def __len__(self) -> int:
        return len(self.all_frames)

    def __getitem__(self, idx: int) -> ScenarioFrame:
        return self.all_frames[idx]


def load_benchmark_splits(num_scenarios: int = 40, seed: int = 42) -> Tuple[BenchmarkDataset, BenchmarkDataset, BenchmarkDataset]:
    """
    Partitions 40 scenarios into 70% Train, 15% Validation, and 15% Test splits
    with no scenario overlap across splits (Section IV-B).
    """
    generator = ScenarioGenerator(seed=seed)
    all_scenarios = generator.generate_batch_scenarios(num_scenarios=num_scenarios)
    
    # Keep Scenario 0 (Table VI Case Study) in Test partition
    test_scenarios = [all_scenarios[0]]
    remaining = all_scenarios[1:]
    
    n_train = int(len(remaining) * 0.70)
    n_val = int(len(remaining) * 0.15)
    
    train_scenarios = remaining[:n_train]
    val_scenarios = remaining[n_train:n_train + n_val]
    test_scenarios.extend(remaining[n_train + n_val:])

    train_ds = BenchmarkDataset(train_scenarios)
    val_ds = BenchmarkDataset(val_scenarios)
    test_ds = BenchmarkDataset(test_scenarios)

    return train_ds, val_ds, test_ds
