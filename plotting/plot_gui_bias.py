"""
Per-slide size bias for each segmentation profile (default, mild_cellprob, gui_thresholds, gui_full),
all with the fine-tuned 24hpf model: median predicted area as % of the hand-annotated area.

Uses the masks that test_gui_settings.py (and evaluate_pipeline.py, for 'default') already saved,
so there is no GPU work and no re-segmentation. Run from the Cellpose_I_Hope environment:
    python plot_gui_bias.py
Writes into the evaluation_gui_settings folder:
    per_slide_bias_profiles.csv, bias_gui_72hpf_slides.png, bias_gui_24hpf_slides.png
"""
import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ================================================================ SETTINGS
ROOT = (r"C:\Users\HelgePretorius\OneDrive - University of Warwick\Documents"
        r"\MS202 Cellular Decision Making\Zebra Fish Files")
BASE24 = ROOT + r"\24hpf.02_Substack_For_Training"
BASE72 = ROOT + r"\72hpf.01_Substack_For_Training"
TEST_SETS = {"24hpf": BASE24 + r"\Individual Slides\Test_Loss",
             "72hpf": BASE72 + r"\Individual Slides\Test_Loss"}
GUI_DIR = BASE72 + r"\evaluation_gui_settings"       # test_gui_settings.py output (cache, profiles.json)
OLD_CACHE = BASE72 + r"\evaluation\cache"            # evaluate_pipeline.py masks (the default profile)
PROFILES = ["default", "mild_cellprob", "gui_thresholds", "gui_full"]
LABELS = {"default": "Default",
          "mild_cellprob": "Mild_Cellprob",
          "gui_thresholds": "GUI_Threshold",
          "gui_full": "GUI_Full"}
COLORS = {"default": "#1f77b4",          # blue
          "mild_cellprob": "#ff7f0e",    # orange
          "gui_thresholds": "#2ca02c",   # green
          "gui_full": "#d62728"}         # red (fixed per profile, so a missing profile never shifts the colours)
# ================================================================


def squeeze2d(a):
    a = np.squeeze(np.asarray(a))
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] <= 4 else a[0]
    return a.astype(np.int64)                         # cached masks can come back as object arrays


def slide_no(name):                                    # sort slides by their last number
    nums = re.findall(r"\d+", str(name))
    return int(nums[-1]) if nums else 0


def count_objects(lab):
    a = np.bincount(lab.ravel())[1:]
    return int((a > 0).sum())


def matched_area_ratios(true, pred):
    """Predicted/true area for each annotated nucleus matched to a prediction at IoU >= 0.5."""
    t, p = true.ravel(), pred.ravel()
    area_t, area_p = np.bincount(t), np.bincount(p)
    sel = (t > 0) & (p > 0)
    if not sel.any():
        return np.array([])
    key = t[sel] * (p.max() + 1) + p[sel]
    uk, inter = np.unique(key, return_counts=True)
    ti, pi = uk // (p.max() + 1), uk % (p.max() + 1)
    iou = inter / (area_t[ti] + area_p[pi] - inter)
    ok = iou >= 0.5
    return area_p[pi[ok]] / area_t[ti[ok]]


def mask_file(profile, tp):
    f = os.path.join(GUI_DIR, "cache", f"{profile}_{tp}.npy")
    if os.path.exists(f):
        return f
    if profile == "default":                           # test_gui_settings.py reused these without copying
        old = os.path.join(OLD_CACHE, f"24model_on_{tp[:2]}_masks.npy")
        if os.path.exists(old):
            return old
    return None


def main():
    from cellpose import io

    rows = []
    for tp, folder in TEST_SETS.items():
        images, labels, names = io.load_images_labels(folder, mask_filter="_seg.npy")
        trues = [squeeze2d(l) for l in labels]
        slides = [os.path.basename(str(n)) for n in names]
        print(f"{tp}: {len(slides)} test slides")
        for profile in PROFILES:
            f = mask_file(profile, tp)
            if f is None:
                print(f"  WARNING: no saved masks for {profile} / {tp}; skipped")
                continue
            preds = list(np.load(f, allow_pickle=True))
            if len(preds) != len(trues):
                print(f"  WARNING: {profile} / {tp} has {len(preds)} masks but {len(trues)} slides; skipped")
                continue
            for slide, t, p in zip(slides, trues, preds):
                p = squeeze2d(p)
                r = matched_area_ratios(t, p)
                rows.append(dict(profile=profile, test_set=tp, slide=slide,
                                 n_annotated=count_objects(t), n_predicted=count_objects(p), n_matched=len(r),
                                 median_pred_over_true_area=round(float(np.median(r)), 3) if len(r) else ""))
            print(f"  {profile}: done")

    if not rows:
        raise SystemExit("No masks were found. Check GUI_DIR and OLD_CACHE at the top of the script.")

    os.makedirs(GUI_DIR, exist_ok=True)
    csv_path = os.path.join(GUI_DIR, "per_slide_bias_profiles.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", csv_path)

    for tp in TEST_SETS:
        d = [r for r in rows if r["test_set"] == tp]
        if not d:
            continue
        order = sorted({r["slide"] for r in d}, key=slide_no)
        fig, ax = plt.subplots(figsize=(9, 5))
        for profile in PROFILES:
            vals = {r["slide"]: r["median_pred_over_true_area"] for r in d if r["profile"] == profile}
            if not vals:
                continue
            y = [vals[s] * 100 if vals.get(s) not in (None, "") else np.nan for s in order]
            ax.plot(order, y, marker="o", color=COLORS.get(profile), label=LABELS.get(profile, profile))
        ax.axhline(100, color="grey", linestyle="--", linewidth=1)          # 100% = no size bias
        ax.set_xlabel("Slide")
        ax.set_ylabel("Median predicted area (% of annotated area)")
        ax.set_title(f"Size bias by segmentation settings, {tp} test slides (24hpf model)")
        ax.legend(title="Settings", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        plt.xticks(rotation=45, ha="right")
        out = os.path.join(GUI_DIR, f"bias_gui_{tp}_slides.png")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)

    prof = os.path.join(GUI_DIR, "profiles.json")                            # overall values, for reference
    if os.path.exists(prof):
        with open(prof) as fh:
            data = json.load(fh)
        print("\nOverall bias ratios stored in profiles.json (median over all matched nuclei):")
        for k, v in data.items():
            print(f"  {k:16s} {v.get('bias')}")


if __name__ == "__main__":
    main()
