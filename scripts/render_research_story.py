"""Render presentation comparisons from committed M3/M4 results."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
M3 = ROOT / "results/m3/lolv1_eval15_windows"
M4 = ROOT / "results/m4/lol_eval15_v1"
OUTPUT = ROOT / "results/presentation"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Optional local PDF export for presentation QA")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.pdf_dir:
        args.pdf_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11, "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 16, "axes.labelpad": 9, "savefig.facecolor": "white",
    })
    sources = []

    def rows(path):
        sources.append(path)
        return read_csv(path)

    def record(path):
        sources.append(path)
        return read_json(path)

    def save(fig, name):
        fig.savefig(str(OUTPUT / (name + ".png")), dpi=300)
        if args.pdf_dir:
            fig.savefig(str(args.pdf_dir / (name + ".pdf")))
            fig.savefig(str(args.pdf_dir / (name + ".svg")))
        plt.close(fig)

    paired = {}
    for model in ("retinexformer", "llformer"):
        paired[model] = {r["name"]: r for r in rows(M3 / model / "metrics.csv")}
    names = sorted(paired["retinexformer"], key=lambda s: int(Path(s).stem))
    assert len(names) == 15 and set(names) == set(paired["llformer"])
    differences = []
    for name in names:
        ret, ll = (paired[model][name] for model in ("retinexformer", "llformer"))
        assert ret["low_sha256"] == ll["low_sha256"] and ret["gt_sha256"] == ll["gt_sha256"]
        differences.append(dict(name=name, ret_psnr=float(ret["psnr"]), ll_psnr=float(ll["psnr"]),
            delta_psnr=float(ret["psnr"])-float(ll["psnr"]),
            delta_ssim=float(ret["ssim"])-float(ll["ssim"])))
    write_csv(OUTPUT / "paired_quality.csv", differences)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.18, top=0.83)
    values = [r["delta_psnr"] for r in differences]
    ax.bar(range(15), values, color=["#277F91" if v >= 0 else "#B56743" for v in values], width=0.65)
    ax.axhline(0, color="#374151", linewidth=0.8)
    ax.set_xticks(range(15))
    ax.set_xticklabels([Path(n).stem for n in names], rotation=45, rotation_mode="anchor", ha="right")
    ax.set_xlabel("LOL-v1 test image")
    ax.set_ylabel("PSNR difference (dB)")
    ax.set_title("Retinexformer minus LLFormer on the same 15 pairs")
    fig.text(0.10, 0.94, "Mean difference {:+.4f} dB | Retinexformer higher on {}/15 images".format(
        statistics.mean(values), sum(v > 0 for v in values)), fontsize=11)
    save(fig, "paired_quality")

    timings = []
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.20, right=0.96, bottom=0.19, top=0.77)
    for i, model in enumerate(("retinexformer", "llformer")):
        bench = record(M3 / model / "benchmark.json")
        measured = [r for r in bench["rows"] if not r["warmup"]]
        assert len(measured) == 5
        seconds = [r["end_to_end_s"] for r in measured]
        ax.scatter(seconds, [i+(j-2)*0.055 for j in range(5)], color=("#277F91", "#B56743")[i], s=45)
        median = statistics.median(seconds)
        ax.plot([median, median], [i-0.20, i+0.20], color="#222222", linewidth=2)
        ax.text(max(seconds)+1.3, i, "{:.2f} s".format(median), va="center")
        timings.extend(dict(model=model, repeat=r["index"], end_to_end_s=r["end_to_end_s"],
            forward_s=r["forward_s"], peak_process_bytes=bench["peak_process_bytes"]) for r in measured)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Retinexformer", "LLFormer"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["end_to_end_s"] for r in timings)*1.21)
    ax.set_ylim(1.45, -0.45)
    ax.set_xlabel("End-to-end time (seconds, lower is faster)")
    ax.set_title("Fixed 111.png, 600 x 400 | Ryzen 5 5625U CPU, 4 threads")
    fig.text(0.20, 0.93, "One warmup + five measured runs | Each dot is one run, vertical line is median", fontsize=10)
    write_csv(OUTPUT / "runtime.csv", timings)
    save(fig, "runtime")

    edge = rows(M4 / "edges/edge_metrics.csv")
    fusion = []
    for arm in ("full", "A", "B", "C", "D"):
        metrics_path = (ROOT / "experiments/m3_evaluation/llformer/metrics.csv" if arm == "full"
                        else M4 / ("eval-" + arm) / "metrics.csv")
        metrics = rows(metrics_path)
        assert len(metrics) == 15
        seam = [float(r["boundary_gradient_mae"]) for r in edge if r["arm"] == arm]
        assert len(seam) == 15
        fusion.append(dict(arm=arm, psnr=statistics.mean(float(r["psnr"]) for r in metrics),
            ssim=statistics.mean(float(r["ssim"]) for r in metrics),
            boundary_gradient_mae=statistics.mean(seam)))
    write_csv(OUTPUT / "fusion_summary.csv", fusion)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.18, top=0.82)
    index = {r["arm"]: r for r in fusion}
    for a, b in (("A", "C"), ("B", "D")):
        ax.plot([index[k]["psnr"] for k in (a,b)], [index[k]["ssim"] for k in (a,b)],
                color="#9CA3AF", linewidth=1.2, zorder=1)
    offsets = {"full":(10, 7), "A":(10, -14), "B":(10, -16), "C":(10, 7), "D":(-145, 5)}
    for r in fusion:
        hann = r["arm"] in ("C", "D")
        label = {"full":"Whole image", "A":"A 128 / Mean", "B":"B 256 / Mean",
                 "C":"C 128 / Hann", "D":"D 256 / Hann"}[r["arm"]]
        ax.scatter(r["psnr"], r["ssim"], color="#374151" if r["arm"]=="full" else
                   ("#B56743" if hann else "#277F91"), marker="s" if hann else "o", s=65, zorder=3)
        ax.annotate(label, (r["psnr"], r["ssim"]), xytext=offsets[r["arm"]],
                    textcoords="offset points", fontsize=10)
    ax.set_xlim(21.3, 24.25)
    ax.set_ylim(0.799, 0.822)
    ax.set_xlabel("Mean RGB PNG PSNR (dB, higher is better)")
    ax.set_ylabel("Mean Gaussian SSIM (higher is better)")
    ax.set_title("Fixed-grid Hann fusion trades PSNR for structural similarity")
    fig.text(0.12, 0.94, "LOL-v1, all 15 pairs | Linked points use the same grid | Archived Apple CPU experiment", fontsize=10)
    save(fig, "fusion_tradeoff")

    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for p in sorted(set(sources))}
    (OUTPUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("Rendered three figures from archived data. All 15 pairs and all five timing repeats retained.")


if __name__ == "__main__":
    main()
