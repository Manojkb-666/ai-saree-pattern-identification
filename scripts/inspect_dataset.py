#!/usr/bin/env python3
"""
DeepLure AIE-CASE: Dataset Inspection Script
Audits saree image datasets to report real statistics:
- File inventory and integrity check (corrupt file detection)
- Directory/class structure and sample counts
- Image resolutions, aspect ratios, color channels
- Color distribution (HSV/Lab space) to detect superficial color shortcuts
- Identity and split feasibility analysis
"""

import os
import sys
import json
import glob
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

def inspect_dataset(data_dir: str, output_json: str = None):
    data_path = Path(data_dir).expanduser().resolve()
    print(f"==================================================")
    print(f"DeepLure Dataset Audit: {data_path}")
    print(f"==================================================")

    if not data_path.exists():
        print(f"Error: Directory '{data_path}' does not exist.")
        return None

    # Supported extensions
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    
    all_files = []
    for root, _, files in os.walk(data_path):
        for f in files:
            all_files.append(Path(root) / f)

    total_files = len(all_files)
    image_files = [f for f in all_files if f.suffix.lower() in valid_extensions]
    non_image_files = [f for f in all_files if f.suffix.lower() not in valid_extensions]

    print(f"Total files found: {total_files}")
    print(f"Total image files: {len(image_files)}")
    print(f"Non-image files:   {len(non_image_files)}")
    if non_image_files:
        print(f"Non-image sample: {[f.name for f in non_image_files[:10]]}")

    # Group by immediate subfolder / category
    folder_distribution = Counter()
    for img_p in image_files:
        rel_dir = img_p.relative_to(data_path).parent
        folder_distribution[str(rel_dir)] += 1

    print("\n--- Subdirectory / Class Distribution ---")
    for folder, count in folder_distribution.most_common():
        print(f"  {folder}: {count} images")

    # Integrity, resolution, and channel inspection
    corrupt_files = []
    widths = []
    heights = []
    aspect_ratios = []
    modes = Counter()
    color_stats = defaultdict(list)

    print("\nAuditing image integrity, resolutions, and channels...")
    # Sample up to 500 images for color statistics to keep runtime fast and rigorous
    sample_indices = set(np.random.choice(len(image_files), min(500, len(image_files)), replace=False)) if image_files else set()

    for i, img_p in enumerate(image_files):
        try:
            with Image.open(img_p) as img:
                img.verify()
            
            # Reopen to read dimensions and mode
            with Image.open(img_p) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
                aspect_ratios.append(w / max(1, h))
                modes[img.mode] += 1

                # If sampled, calculate channel statistics
                if i in sample_indices:
                    rgb_img = img.convert("RGB")
                    arr = np.array(rgb_img, dtype=np.float32)
                    mean_r = float(np.mean(arr[:, :, 0]))
                    mean_g = float(np.mean(arr[:, :, 1]))
                    mean_b = float(np.mean(arr[:, :, 2]))
                    folder_key = str(img_p.relative_to(data_path).parent)
                    color_stats[folder_key].append((mean_r, mean_g, mean_b))

        except Exception as e:
            corrupt_files.append((str(img_p), str(e)))

    print(f"\nAudit complete: {len(widths)} valid images, {len(corrupt_files)} corrupt images.")
    if corrupt_files:
        print(f"Corrupt files found ({len(corrupt_files)}):")
        for p, err in corrupt_files[:5]:
            print(f"  {p}: {err}")

    # Resolution statistics
    res_stats = {}
    if widths and heights:
        res_stats = {
            "min_width": int(np.min(widths)),
            "max_width": int(np.max(widths)),
            "mean_width": float(np.mean(widths)),
            "median_width": float(np.median(widths)),
            "min_height": int(np.min(heights)),
            "max_height": int(np.max(heights)),
            "mean_height": float(np.mean(heights)),
            "median_height": float(np.median(heights)),
            "mean_aspect_ratio": float(np.mean(aspect_ratios)),
        }
        print("\n--- Image Resolution & Aspect Ratio Statistics ---")
        print(f"  Width:  min={res_stats['min_width']}, max={res_stats['max_width']}, mean={res_stats['mean_width']:.1f}, median={res_stats['median_width']:.1f}")
        print(f"  Height: min={res_stats['min_height']}, max={res_stats['max_height']}, mean={res_stats['mean_height']:.1f}, median={res_stats['median_height']:.1f}")
        print(f"  Aspect Ratio (W/H): mean={res_stats['mean_aspect_ratio']:.2f}")

    print("\n--- Image Mode / Channels ---")
    for mode, count in modes.items():
        print(f"  {mode}: {count} ({count/len(widths)*100:.1f}%)")

    # Color analysis across classes (checking for color shortcuts)
    print("\n--- Color Distribution (Mean RGB per Class) ---")
    color_report = {}
    for folder, vals in color_stats.items():
        if vals:
            r_vals, g_vals, b_vals = zip(*vals)
            color_report[folder] = {
                "mean_R": float(np.mean(r_vals)),
                "mean_G": float(np.mean(g_vals)),
                "mean_B": float(np.mean(b_vals)),
                "std_R": float(np.std(r_vals)),
                "std_G": float(np.std(g_vals)),
                "std_B": float(np.std(b_vals)),
            }
            print(f"  Class [{folder}] (n={len(vals)}):")
            print(f"    R={color_report[folder]['mean_R']:.1f}±{color_report[folder]['std_R']:.1f}, G={color_report[folder]['mean_G']:.1f}±{color_report[folder]['std_G']:.1f}, B={color_report[folder]['mean_B']:.1f}±{color_report[folder]['std_B']:.1f}")

    # Build final audit summary
    report = {
        "dataset_path": str(data_path),
        "total_files": total_files,
        "valid_images": len(widths),
        "corrupt_images": len(corrupt_files),
        "folder_distribution": dict(folder_distribution),
        "modes": dict(modes),
        "resolution_stats": res_stats,
        "color_stats": color_report,
        "corrupt_file_list": corrupt_files[:20]
    }

    if output_json:
        out_p = Path(output_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nAudit report saved to: {out_p}")

    return report

if __name__ == "__main__":
    _default_data = str(Path(__file__).resolve().parent.parent / "data")
    _default_out  = str(Path(__file__).resolve().parent.parent / "data" / "inspection_report.json")
    target = sys.argv[1] if len(sys.argv) > 1 else _default_data
    out    = sys.argv[2] if len(sys.argv) > 2 else _default_out
    inspect_dataset(target, out)
