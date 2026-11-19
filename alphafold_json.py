# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 21:54:42 2026

@author: Grace
"""

import csv
import json
import re

# Map your spreadsheet strings to standard AlphaFold Server CCD codes
ION_MAP = {
    "Mn2+": "MN",
    "Mg2+": "MG",
    "Zn2+": "ZN",
    "Pb2+": "PB"
}

jobs = []

# Path to your spreadsheet
with open(r"E:\downloads\selected_real_complexes_second_target.csv", mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for idx, row in enumerate(reader, start=1):
        job_sequences = []
        
        # 1. Parse RNA chain sequence (with count)
        if row["target_rna"].strip():
            job_sequences.append({
                "rnaSequence": {
                    "sequence": row["target_rna"].strip().upper(),
                    "count": 1
                }
            })
            
        # 2. Parse DNA chain sequence (with count)
        if row["dnazyme"].strip():
            job_sequences.append({
                "dnaSequence": {
                    "sequence": row["dnazyme"].strip().upper(),
                    "count": 1
                }
            })
            
        # 3. Parse matching Ion instances (with ion key and count)
        raw_ions = row["predicted_metal_ions"]
        found_ions = re.findall(r"([A-Za-z0-9\+]+)", raw_ions)
        
        for ion in found_ions:
            if ion in ION_MAP:
                job_sequences.append({
                    "ion": {
                        "ion": ION_MAP[ion],
                        "count": 1
                    }
                })
        
        # Construct the precise documentation schema entry
        job = {
            "name": f"Real_second_target{idx}",
            "modelSeeds": [],
            "sequences": job_sequences,
            "dialect": "alphafoldserver",
            "version": 1
        }
        jobs.append(job)

# Save to your downloads directory
output_path = r"E:\downloads\real_second_target.json"
with open(output_path, "w", encoding="utf-8") as out_f:
    json.dump(jobs, out_f, indent=2)

print(f"Success! Generated a completely compliant JSON with {len(jobs)} jobs at: {output_path}")
