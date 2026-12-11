import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

cfg_scales = np.array([1, 3, 5, 7])

# Each dataset contains:
#   masked[class-1, cfg-1]
#   uniform[class-1, cfg-1]
#   dirichlet[class-1, cfg-1]
#
# DFM classes 1-5 correspond to Dirichlet classes 0-4.

data = {

    "Fly Brain": {

        "uniform": np.array([
            [92.234818, 67.777435, 80.120178, 95.942352],
            [192.583679, 77.338257, 51.056641, 48.997101],
            [250.761414, 101.567734, 88.832321, 108.733704],
            [73.688232, 41.869934, 73.565887, 127.456848],
            [196.691895, 137.678070, 211.550171, 272.993713],
        ]),

        "dirichlet": np.array([
            [108.898956, 54.572937, 53.796509, 56.237335], # DFM class 1
            [221.357483, 97.120331, 52.249451, 60.815125], # DFM class 2
            [257.289795, 96.992096, 67.616959, 77.179825], # DFM class 3
            [79.553162, 35.907532, 33.051208, 48.217285],  # DFM class 4
            [248.454041, 120.555359, 154.143234, 209.153015], # DFM class 5
        ]),
        "schedlinear": np.array([
            [104.268341, 64.909180, 69.184753, 83.336777],
            [227.974304, 94.814972, 49.797089, 38.707611],
            [272.042450, 104.030167, 87.350983, 96.607819],
            [82.111023, 40.326141, 45.013336, 85.754089],
            [252.094452, 117.079834, 153.113495, 212.539124],
        ]),
    },
}

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

output_dir = Path("fbd_plots")
output_dir.mkdir(exist_ok=True)

models = [
    ("uniform", "DFM (Uniform)"),
    ("dirichlet", "Dirichlet FM"),
    ("schedlinear", "Sched Linear"),
]

for dataset_name, dataset in data.items():

    for class_idx in range(5):
        class_number = class_idx + 1

        plt.figure(figsize=(6, 4.5))

        for key, label in models:
            plt.plot(
                cfg_scales,
                dataset[key][class_idx],
                marker="o",
                linewidth=2,
                markersize=6,
                label=label,
            )

        plt.xlabel("CFG Scale")
        plt.ylabel("FBD")
        plt.title(f"{dataset_name} — Class {class_number}")

        plt.xticks(cfg_scales)
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()

        filename = (
            f"{dataset_name.lower().replace(' ', '_')}"
            f"_class_{class_number}.pdf"
        )

        plt.savefig(output_dir / filename, bbox_inches="tight")
        plt.close()