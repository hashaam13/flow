
import os
import re

directory = "/home/hmuhammad/flow/dirichlet_fb/"

pattern = re.compile(
    r"^(dirichlet_fb_cond_cls)([0-4])_(cfg)(\d+)\.0(\.npy)$"
)

for filename in os.listdir(directory):
    match = pattern.match(filename)

    if match:
        prefix, cls, cfg, cfg_value, extension = match.groups()

        new_name = (
            f"{prefix}{int(cls) + 1}_"
            f"{cfg}{cfg_value}{extension}"
        )

        old_path = os.path.join(directory, filename)
        new_path = os.path.join(directory, new_name)

        if os.path.exists(new_path):
            print(f"Skipping (target exists): {new_name}")
            continue

        os.rename(old_path, new_path)
        print(f"{filename} -> {new_name}")

print("Renaming complete.")
