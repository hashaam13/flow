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
    "Melanoma": {

        "uniform": np.array([
            [34.529312, 26.989929, 99.963531, 213.949783],
            [32.239929, 25.731018, 135.150192, 292.734650],
            [28.696060, 26.380615, 33.488861, 55.695435],
            [22.275589, 20.584488, 51.441360, 85.702850],
            [24.824585, 11.390793, 33.506729, 76.968323],
        ]),

        "dirichlet": np.array([
            [22.183502, 11.348022, 35.531967, 73.508850],  # DFM class 1
            [13.015518, 24.424438, 89.965805, 175.717804], # DFM class 2
            [6.194962, 10.803040, 35.252075, 75.923233],   # DFM class 3
            [6.505768, 31.284958, 74.358231, 123.751038],  # DFM class 4
            [10.294479, 8.747711, 26.137299, 51.033264],   # DFM class 5
        ]),
        "schedtrapezoid": np.array([
            [45.539780, 23.807922, 27.421753, 46.596283],
            [38.079926, 18.036560, 55.145874, 104.442017],
            [30.932281, 29.304962, 28.744766, 41.294250],
            [25.500290, 18.250336, 37.261353, 56.448120],
            [32.343781, 12.306793, 9.033920, 14.345825],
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
    ("schedtrapezoid", "Sched Trapezoid"),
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