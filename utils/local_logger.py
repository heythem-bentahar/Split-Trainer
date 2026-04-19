from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt


class LocalLogger:
    def __init__(self, save_dir, run_name="run"):
        self.save_dir = Path(save_dir)
        self.run_dir = self.save_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = {}
        self.csv_path = self.run_dir / "metrics.csv"
        self.json_path = self.run_dir / "metrics.json"

    def log(self, data: dict):
        for key, value in data.items():
            if hasattr(value, "item"):
                value = value.item()
            self.metrics.setdefault(key, []).append(value)

    def save_csv(self):
        all_keys = sorted(self.metrics.keys())
        max_len = max((len(v) for v in self.metrics.values()), default=0)

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(all_keys)
            for i in range(max_len):
                row = []
                for key in all_keys:
                    values = self.metrics.get(key, [])
                    row.append(values[i] if i < len(values) else "")
                writer.writerow(row)

    def save_json(self):
        with open(self.json_path, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def plot_series(self, keys, title, filename):
        plt.figure(figsize=(10, 6))
        plotted = False

        for key in keys:
            values = self.metrics.get(key, [])
            if len(values) == 0:
                continue
            plt.plot(range(len(values)), values, label=key)
            plotted = True

        if not plotted:
            plt.close()
            return

        plt.title(title)
        plt.xlabel("Step / Epoch")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.run_dir / filename)
        plt.close()

    def plot_all_main_curves(self):
        self.plot_series(
            ["avg train loss all clients", "Validation avg loss all clients"],
            "Loss",
            "loss_curves.png",
        )
        self.plot_series(
            ["avg train f1 all clients", "Validation avg f1 all clients"],
            "F1",
            "f1_curves.png",
        )
        self.plot_series(
            ["avg train bal acc all clients", "validation avg accuracy all clients"],
            "Balanced Accuracy",
            "balanced_accuracy_curves.png",
        )
        self.plot_series(
            ["avg train f1 macro all clients", "Validation avg f1 macro all clients"],
            "Macro F1",
            "macro_f1_curves.png",
        )