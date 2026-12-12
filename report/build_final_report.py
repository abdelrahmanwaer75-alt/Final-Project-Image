"""Build the CSE281 report from the project's saved experiment outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"
OUT = REPORT / "CSE281_Final_Project_Report.pdf"


def read_csv(name: str) -> list[dict[str, str]]:
    with (EXPERIMENTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


development = read_csv("development_method_summary.csv")
test = read_csv("test_summary.csv")
noise = read_csv("noise_robustness_summary.csv")
ablations = read_csv("ablation_study_results.csv")
edge = read_csv("edge_detection_comparison.csv")
point_line = read_csv("point_line_edge_comparison.csv")
restoration = read_csv("restoration_summary.csv")
tuning = read_csv("tuning_parameter_sweeps.csv")
hand = read_csv("hand_worked_examples.csv")
rle = read_csv("rle_compression.csv")
metadata = json.loads((EXPERIMENTS / "run_metadata.json").read_text())
cfd = json.loads((EXPERIMENTS / "cfd_generalization_summary.json").read_text())
stages = read_csv("test_stage_time_summary.csv")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=27, leading=32, textColor=colors.HexColor("#12343b"),
    alignment=TA_CENTER, spaceAfter=14,
))
styles.add(ParagraphStyle(
    name="Sub", parent=styles["Normal"], fontSize=11.5, leading=16,
    textColor=colors.HexColor("#475569"), alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="H1x", parent=styles["Heading1"], fontSize=17, leading=21,
    textColor=colors.HexColor("#0f766e"), spaceBefore=6, spaceAfter=7,
    keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="H2x", parent=styles["Heading2"], fontSize=11.5, leading=14,
    textColor=colors.HexColor("#164e63"), spaceBefore=6, spaceAfter=4,
    keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="Bodyx", parent=styles["BodyText"], fontSize=8.8, leading=12,
    spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Smallx", parent=styles["BodyText"], fontSize=7.1, leading=9,
    textColor=colors.HexColor("#475569"), spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="Cell", parent=styles["BodyText"], fontSize=6.8, leading=8.3,
))
styles.add(ParagraphStyle(
    name="Caption", parent=styles["BodyText"], fontSize=7.4, leading=9,
    textColor=colors.HexColor("#475569"), alignment=TA_CENTER,
    spaceBefore=3, spaceAfter=7,
))


def para(text: str, style: str = "Bodyx") -> Paragraph:
    return Paragraph(text, styles[style])


def table(data: list[list[object]], widths: list[float]) -> Table:
    cells = [[para(str(value), "Cell") for value in row] for row in data]
    result = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12343b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f1f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def test_chart() -> Drawing:
    drawing = Drawing(470, 190)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 45, 38, 405, 125
    chart.data = [[float(row["mean_iou"]) for row in test]]
    chart.categoryAxis.categoryNames = [
        row["method"].replace(" (C=33)", "\n(C=33)") for row in test
    ]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 0.16
    chart.valueAxis.valueStep = 0.04
    chart.bars[0].fillColor = colors.HexColor("#0f766e")
    chart.barWidth = 32
    chart.groupSpacing = 24
    drawing.add(chart)
    drawing.add(String(
        45, 177, "Concrete400 held-out Test · mean IoU",
        fontSize=9, fillColor=colors.HexColor("#12343b"),
    ))
    return drawing


def noise_chart() -> Drawing:
    drawing = Drawing(470, 180)
    chart = HorizontalLineChart()
    chart.x, chart.y, chart.width, chart.height = 45, 60, 405, 92
    families = ["Gaussian", "Poisson", "Salt-and-pepper", "Speckle"]
    chart.categoryAxis.categoryNames = ["low", "mid", "high"]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 0.20
    chart.valueAxis.valueStep = 0.05
    chart.data = []
    for family in families:
        group = sorted(
            (row for row in noise if row["noise"] == family),
            key=lambda row: float(row["level"]),
        )
        chart.data.append([float(row["mean"]) for row in group])
    palette = ["#0f766e", "#2563eb", "#d97706", "#7c3aed"]
    for index, value in enumerate(palette):
        chart.lines[index].strokeColor = colors.HexColor(value)
    drawing.add(chart)
    drawing.add(String(
        45, 165, "Baseline 1 · ordinal severity within each noise family",
        fontSize=9, fillColor=colors.HexColor("#12343b"),
    ))
    for index, family in enumerate(families):
        x = 48 + index * 102
        drawing.add(String(
            x, 2, family, fontSize=6.5,
            fillColor=colors.HexColor(palette[index]),
        ))
    return drawing


def footer(canvas, document) -> None:
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(18 * mm, 10 * mm,
                     "CSE281 · Concrete Crack Detection and Segmentation")
    canvas.drawRightString(width - 18 * mm, 10 * mm, str(document.page))
    canvas.restoreState()


story: list[object] = []

# Cover.
story += [
    Spacer(1, 48 * mm),
    para("CSE281 · DIGITAL IMAGE PROCESSING", "Sub"),
    Spacer(1, 8 * mm),
    para("Concrete Crack Detection<br/>and Segmentation", "CoverTitle"),
    para("Classical image processing · Evaluation · Browser-based demo", "Sub"),
    Spacer(1, 25 * mm),
    para("Alamein International University<br/>Final Project Report · December 2026", "Sub"),
    Spacer(1, 12 * mm),
    para("Concrete400 · 379 paired images · Development-only selection · Held-out evaluation", "Smallx"),
    PageBreak(),
]

# 1. Abstract, problem, metric and data.
story += [
    para("Abstract", "H1x"),
    para(
        "This project builds a reproducible classical-image-processing workflow to segment "
        "cracks in concrete photographs. Two threshold baselines and three complete pipelines "
        "are compared alongside enhancement, restoration, frequency filtering, morphology, "
        "detector, noise, parameter, ablation, timing and lossless-compression studies. "
        "Baseline 1 was selected on Development mean IoU and reached 0.1322 ± 0.1176 on the "
        "untouched 114-image Concrete400 Test split. Pipeline B reached 0.1092 ± 0.0892. "
        "A 118-image CrackForest evaluation reached 0.0533 ± 0.0587, showing limited transfer. "
        "The system includes an HTML interface for single, multiple and folder-based image "
        "inspection, plus a Windows launcher and automated tests.",
    ),
    para("Introduction and problem statement", "H1x"),
    para(
        "A maintenance inspector needs a repeatable way to highlight candidate cracks in "
        "photographs of concrete surfaces. The pipeline returns a binary pixel mask, a visual "
        "overlay, crack-pixel area, connected-component count and component boxes. A false "
        "negative may hide a real crack; a false positive may waste review time or direct "
        "attention to harmless texture. The output is therefore a screening aid and not a "
        "structural safety decision.",
    ),
    para("Metric and data", "H2x"),
    para(
        "IoU is the primary metric because it penalizes both missed crack pixels and excess "
        "foreground while measuring mask overlap. Precision, recall and F1 explain the error "
        "balance. Concrete400 contains 379 paired 512×512 images and binary masks; seed 42 "
        "creates 265 Development and 114 Test pairs. Tuning and method selection use only "
        "Development. The separate CrackForest Dataset (CFD) is used only for generalization, "
        "with no CFD tuning. Concrete400 is from Zenodo record 21193945 (CC BY 4.0); respect "
        "the CFD repository's non-commercial research-use terms.",
    ),
    PageBreak(),
]

# 2. Image analysis.
story += [
    para("Image analysis and design decisions", "H1x"),
    para(
        "The source images are 512×512 colour photographs. The shared loader converts BGR "
        "to RGB, prepares uint8 grayscale consistently for image-processing functions, and "
        "loads binary reference masks. The sample histogram is multi-peaked rather than "
        "separable into a single clean foreground/background split. Point transforms alter "
        "the intensity distribution, while local enhancement can amplify aggregate texture; "
        "this motivated comparing both global and adaptive thresholds instead of assuming "
        "one enhancement is universally beneficial.",
    ),
    Image(str(EXPERIMENTS / "enhancement_histograms.png"), width=168 * mm, height=105 * mm),
    para("Figure 1. Intensity histograms for enhancement and smoothing examples. Source: experiments/enhancement_histograms.png.", "Caption"),
    para(
        "Figure 1 shows how negative, log, gamma, contrast stretch, equalization, CLAHE and "
        "smoothing reshape the sample intensity distribution. Histogram changes alone do "
        "not prove better segmentation; Development IoU is used to compare the downstream "
        "mask. Shadows, aggregate texture and low-contrast thin cracks are the main observed "
        "image conditions that shaped the pipeline choices.",
    ),
    PageBreak(),
]

# 3. Frequency-domain study.
story += [
    para("Frequency-domain study", "H1x"),
    para(
        "For a representative concrete photograph, the centered log-magnitude spectrum "
        "concentrates much of the energy near the origin. A Gaussian low-pass mask "
        "attenuates high-frequency texture and fine edges, while also blurring thin crack "
        "boundaries. The inverse DFT reconstructs the filtered image. D0 is compared at "
        "15, 30 and 45, and the scripts also implement ideal and Butterworth low/high-pass "
        "masks for comparison with spatial smoothing.",
    ),
    Image(str(FIGURES / "spectrum_before_after.png"), width=105 * mm, height=95 * mm),
    para("Figure 2. Centered log-magnitude spectrum before and after Gaussian low-pass filtering (D0=30) on image_001.jpg. Source: src/frequency.py.", "Caption"),
    para(
        "D0=30 was strongest within the recorded Gaussian low-pass development sweep "
        "(mean IoU 0.1860 versus 0.1726 at D0=15 and 0.1711 at D0=45). It remains a "
        "setting-specific comparison rather than a universal cutoff recommendation.",
    ),
    PageBreak(),
]

# 4. Resolution and grayscale study.
story += [
    para("Resolution and gray-level study", "H1x"),
    para(
        "On a representative Development image, the analysis reduced resolution and gray "
        "levels and compared IoU with the full-resolution prediction. The rule was to retain "
        "at least 90% of the full-resolution IoU. In this single-image diagnostic, the lowest "
        "tested spatial size meeting the rule was 32×32, and the lowest tested gray-level "
        "count was 2. These values are not dataset-wide quality guarantees; the fixed threshold "
        "can remain unchanged under coarse quantization for this particular image.",
    ),
    para("Figure 3. Resolution reductions with the reference mask and resulting IoU labels. Source: experiments/resolution_study.png.", "Caption"),
    Image(str(EXPERIMENTS / "resolution_study.png"), width=165 * mm, height=74 * mm),
    para("Figure 4. Gray-level reductions with the reference mask and resulting IoU labels. Source: experiments/graylevel_study.png.", "Caption"),
    Image(str(EXPERIMENTS / "graylevel_study.png"), width=165 * mm, height=74 * mm),
    para(
        "These analyses support keeping the 512×512 input for consistent measurements "
        "while documenting that the simple threshold result can be sensitive to surface "
        "appearance rather than raw pixel count alone.",
    ),
    PageBreak(),
]

# 4. Methods.
story += [
    para("Methodology and pipeline design", "H1x"),
    para(
        "The pipeline consumes uint8 RGB input (0–255), converts it to uint8 grayscale "
        "(0–255), and produces binary masks {0,1} internally; display masks are uint8 {0,255}. "
        "Each configuration lists stage input/output types, value ranges, parameters and "
        "border rules in configs/. Measurements use the same shared component-analysis path.",
    ),
    para("Table 1. Compared baselines and complete pipelines", "Caption"),
    table([
        ["Method", "Ordered stages / core settings", "Design decision"],
        ["Baseline 1", "Gray → inverse fixed threshold 127", "Raw global-threshold reference"],
        ["Baseline 2", "Gray → inverse Otsu → 3×3 opening", "Adaptive global split plus speck removal"],
        ["Pipeline A", "CLAHE (clip 2, 8×8) → Gaussian 5×5 → Otsu", "Local contrast before a global split"],
        ["Pipeline B", "Median 5×5 → CLAHE (clip 3, 8×8) → adaptive Gaussian (31, C=33) → 3×3 rectangular closing", "Noise suppression and local illumination response"],
        ["Pipeline C", "9×9 elliptical black-hat → Otsu → 3×3 elliptical closing → hole fill → remove components <20 px", "Emphasize dark thin structures and refine objects"],
    ], [27 * mm, 90 * mm, 51 * mm]),
    para("Design rationale and block diagram", "H2x"),
    para(
        "Input RGB uint8 → grayscale uint8 → method-specific enhancement/filter → binary "
        "segmentation mask → morphology (where configured) → connected components, area and "
        "boxes → overlay and per-image timing. Baseline 1 is intentionally simple. Baseline 2 "
        "follows the required Otsu-plus-opening baseline. Pipeline A tests enhancement and "
        "smoothing; Pipeline B introduces noise removal and local thresholding; Pipeline C "
        "adds black-hat enhancement, hole filling and component filtering. Full typed stage "
        "details are stored in each JSON configuration, including neighborhood border handling.",
    ),
    para(
        "The final method is selected on Development mean IoU. Complexity is not treated as "
        "evidence of quality: the simple baseline is allowed to win when the held-out data "
        "supports it.",
    ),
    PageBreak(),
]

# 5. NumPy and hand-worked examples.
manual_rows = []
for operation in [
    "MSE", "PSNR", "IoU", "3x3 mean filter",
    "3x3 box blur, replicated border", "3x3 box blur, reflect border",
    "3x3 median filter center", "3x3 max filter center",
    "3x3 min filter center", "3x3 midpoint filter center",
    "3x3 alpha-trimmed filter center", "Otsu threshold", "Sobel magnitude",
    "Frequency DFT/IDFT", "RLE lossless reconstruction",
]:
    row = next((item for item in hand if item["operation"] == operation), None)
    if row:
        manual_rows.append([
            operation,
            row.get("hand_result", ""),
            row.get("numpy_result", ""),
            "Pass" if row.get("equal") == "True" else "Review",
        ])

story += [
    para("NumPy implementations and worked checks", "H1x"),
    para(
        "The project includes team-written NumPy implementations for box filtering, "
        "sharpening, order-statistic filters, binary morphology, Otsu thresholding, Sobel "
        "magnitude and frequency-domain transforms. The experiment log also compares outputs "
        "against OpenCV or a hand-computed patch. Neighbourhood filters state their border "
        "handling; comparisons use matching border conventions.",
    ),
    para("Table 2. Selected hand-computed values and implementation checks", "Caption"),
    table([["Operation", "Hand value", "NumPy output", "Check"]] + manual_rows,
          [44 * mm, 35 * mm, 70 * mm, 19 * mm]),
    para(
        "For example, the 3×3 patch [[1,2,3],[4,5,6],[7,8,9]] has a 3×3 mean output "
        "[[2,3,4],[4,5,6],[6,7,8]] under the recorded replicated-border rule. A 2×2 metric "
        "example yields MSE=1, PSNR=48.1308 dB and IoU=1/3. Erosion/dilation, OpenCV order "
        "filters, Laplacian sharpening, DFT/IDFT and RLE checks are also present in "
        "experiments/hand_worked_examples.csv. This is a selected summary; the CSV preserves "
        "all checked outputs.",
    ),
    PageBreak(),
]

# 6. Evaluation results.
story += [
    para("Evaluation protocol and held-out results", "H1x"),
    para(
        f"The 265-image Development split selected {metadata['selected_by_development']} "
        f"with mean IoU {float(next(row['mean_iou'] for row in development if row['method'] == metadata['selected_by_development'])):.4f}. "
        "The held-out Test set contains 114 images and was not used to tune the selected "
        "method. Per-image results, including best and worst cases, are stored in "
        "experiments/test_per_image_metrics.csv.",
    ),
    test_chart(),
    para("Figure 5. Mean IoU for all five methods on Concrete400 Test. Standard deviations and best/worst images are reported in Table 3.", "Caption"),
    para("Table 3. Held-out Test IoU summary", "Caption"),
    table([
        ["Method", "Mean IoU", "Std", "Best (image)", "Worst (image)"],
    ] + [[
        row["method"], f"{float(row['mean_iou']):.4f}",
        f"{float(row['std_iou']):.4f}",
        f"{float(row['best_iou']):.4f} ({row['best_image']})",
        f"{float(row['worst_iou']):.4f} ({row['worst_image']})",
    ] for row in test], [42 * mm, 20 * mm, 15 * mm, 47 * mm, 47 * mm]),
    para(
        "Baseline 1 has Test precision 0.1779, recall 0.7803 and F1 0.2172. High recall "
        "does not compensate for its low precision. Pipeline B is the strongest proposed "
        "pipeline on this Test set, but it remains below the selected baseline. This result "
        "is reported as measured rather than presenting pipeline complexity as a gain.",
    ),
    PageBreak(),
]

# 7. Controlled experiments and ablations.
ablation_lookup = {row["method"]: float(row["mean"]) for row in ablations}
enhancement = read_csv("enhancement_comparison.csv")
story += [
    para("Enhancement, restoration and ablation studies", "H1x"),
    para(
        "Point transforms compare negative, log, gamma and contrast stretching; histogram "
        "equalization and CLAHE; mean, Gaussian and median smoothing; and Laplacian and "
        "gradient sharpening. Each is followed by a consistent Otsu comparison on the "
        "Development images. The log includes histograms and example outputs. No single "
        "transform improves every image, which supports selecting the complete pipeline "
        "from measured Development evidence.",
    ),
    para("Table 4. Pipeline B ablations on 265 Development images", "Caption"),
    table([
        ["Configuration", "Mean IoU", "Interpretation"],
        ["Full Pipeline B (C=33)", f"{ablation_lookup['full_pipeline_b']:.4f}", "Reference configuration"],
        ["No median", f"{ablation_lookup['no_median']:.4f}", "Lower score; smoothing mattered in this configuration"],
        ["Otsu instead of adaptive", f"{ablation_lookup['otsu_instead_adaptive']:.4f}", "Local threshold helped this configuration"],
        ["No closing", f"{ablation_lookup['no_closing']:.4f}", "Change is small; no demonstrated benefit"],
        ["No CLAHE, C held at 33", f"{ablation_lookup['no_clahe']:.4f}", "Confounded; retune C before causal interpretation"],
    ], [52 * mm, 23 * mm, 96 * mm]),
    para(
        "At least four ablations are recorded; the table shows selected comparisons. The "
        "no-CLAHE result is intentionally qualified because the adaptive-threshold C value "
        "was not retuned. Spatial and frequency sweeps cover three kernel sizes, three D0 "
        "values, threshold methods, three structuring-element sizes and two shapes. The "
        f"experiment sweep file contains {len(tuning)} parameter rows.",
    ),
    para("Restoration and frequency domain", "H2x"),
    para(
        f"Mean, Gaussian, median, max, min, midpoint, alpha-trimmed and Gaussian frequency "
        f"low-pass filters are compared by noise family and level with MSE and PSNR. "
        f"{len(restoration)} summarized noise/filter groups are preserved in "
        "experiments/restoration_summary.csv; per-run results are in "
        "experiments/restoration_per_run.csv. Frequency filtering supports ideal, "
        "Butterworth and Gaussian low/high-pass masks, with centered spectra and inverse "
        "DFT. The Gaussian D0 sweep found 30 strongest among the tested 15/30/45 values "
        "for its recorded Development comparison; this is not a universal optimum.",
    ),
    para("Detector comparisons", "H2x"),
    para(
        f"Roberts, Prewitt, Sobel, Laplacian and LoG are evaluated against ground truth; "
        f"their Development means range from {min(float(x['mean_iou']) for x in edge):.4f} "
        f"to {max(float(x['mean_iou']) for x in edge):.4f}. Point, line, Canny and Hough "
        f"variants range from {min(float(x['mean_iou']) for x in point_line):.4f} to "
        f"{max(float(x['mean_iou']) for x in point_line):.4f}, below the selected baseline.",
    ),
    PageBreak(),
]

# 8. Noise, external data and failures.
story += [
    para("Robustness and failure analysis", "H1x"),
    noise_chart(),
    para("Figure 6. Baseline 1 under three ordinal severity levels for four noise families. Exact family-specific levels and mean ± std are in experiments/noise_robustness_summary.csv.", "Caption"),
    para(
        "The robustness study uses 20 Development images, three fixed seeds and three "
        "levels for each of Gaussian, Poisson, salt-and-pepper and speckle noise (60 "
        "observations per family/level). Mean IoU declines with stronger noise within each "
        "family. Noise levels use family-specific scales and are not directly comparable "
        "across families.",
    ),
    para("External dataset and test failures", "H2x"),
    para(
        f"The frozen Concrete400-selected Baseline 1 obtains CFD mean IoU "
        f"{cfd['mean_iou']:.4f} ± {cfd['std_iou']:.4f} on {cfd['test_images']} images "
        f"(best {cfd['best_iou']:.4f}; worst {cfd['worst_iou']:.4f}). In the 20 worst "
        "Concrete400 Test cases, 17 are categorized as texture/shadow false positives and "
        "3 as missed low-contrast cracks. Figure 7 shows both failure directions: image_117 "
        "predicts only 35 crack pixels (recall ≈0.007), while image_002 predicts about "
        "183k pixels (recall ≈0.953 but poor precision). The most common failure is excess "
        "foreground from dark texture/shadows after global thresholding. A concrete next "
        "fix is local background/illumination correction, tuned only on Development.",
    ),
    Image(str(FIGURES / "failure_examples.png"), width=168 * mm, height=72 * mm),
    para("Figure 7. Original, ground truth, prediction and two pipeline stages for the two worst examples. Source: experiments/failures/image_117 and image_002.", "Caption"),
    para(
        "On the 114-image Test set, the connected-component measurement stage averages "
        f"{float(next(x['mean'] for x in stages if x['stage'] == 'Connected-component measurement')):.2f} ms "
        "per image (std 7.06 ms), while fixed thresholding averages 0.10 ms. These timings "
        "are specific to the recorded host and timer boundaries.",
    ),
    PageBreak(),
]

# 9. Runnable app, contributions, ethics and disclosure.
story += [
    para("Runnable application, team and responsible use", "H1x"),
    para(
        "The project has a single-image command-line entry point in src/run_pipeline.py "
        "and a local HTML application served by app/server.py. The browser can select one "
        "image, several images, or a complete folder (including subfolders); it processes "
        "files sequentially and groups masks, overlays, measurements and expandable stage "
        "previews under each filename. Per-image masks and overlays can be downloaded. "
        "The Windows run-project.ps1 launcher can also run tests or experiments before "
        "starting the app. The local interface is not publicly deployed; render.yaml is "
        "prepared for a later deployment.",
    ),
    para("Table 5. Milestone work packages and associated final artifacts", "Caption"),
    table([
        ["Member / proposed package", "Associated repository files", "Related experiments"],
        ["Ahmed Kamal Ali — Tech lead, data/baselines", "src/data.py, src/pipeline.py, configs/, README.md", "Split, baseline comparison, Development selection"],
        ["Abdelrahman Mohamed Ahmed — Enhancement", "src/enhancement.py", "Enhancement/histogram comparison and kernel sweep"],
        ["Mohamed Hamed Ahmed — Restoration/frequency", "src/restoration.py, src/frequency.py", "Noise restoration MSE/PSNR and D0 comparison"],
        ["Mahmoud Abdenasser Morsi — Segmentation", "src/segmentation.py", "Threshold, edge, point/line and Hough comparisons"],
        ["Rawan Hassan Ahmed — Morphology/evaluation", "src/morphology.py, src/evaluate.py, src/run_pipeline.py", "Morphology ablations, test metrics and failure analysis"],
    ], [48 * mm, 58 * mm, 67 * mm]),
    para(
        "The member names and proposed work packages come from Milestone 1. The table maps "
        "those work packages to related final artifacts; the milestone does not prove "
        "individual commit ownership or which member personally ran each saved experiment.",
        "Smallx",
    ),
    para("Limitations, ethics and AI-tool disclosure", "H2x"),
    para(
        "Masks are not physical crack-width measurements because no scale calibration is "
        "available. Results are not validated for field use, other cameras, weather or every "
        "concrete surface. A miss can obscure a real defect; a false positive can waste "
        "inspection time. Human and engineering review remains necessary. Public dataset "
        "licenses and CFD research-use terms must be respected. AI coding assistance was "
        "used during implementation and documentation of the launcher, web interface and "
        "project materials. The team remains responsible for verifying, explaining and "
        "defending every submitted line and result.",
    ),
    para("Conclusion", "H2x"),
    para(
        "The current reproducible choice is the simplest fixed-threshold baseline by "
        "Development mean IoU, despite its limits. The project provides a runnable pipeline, "
        "multi-image browser demo, controlled experiments, external generalization check, "
        "lossless output compression and failure evidence. The next technical improvement "
        "is Development-tuned illumination correction followed by a new untouched evaluation "
        "set.",
    ),
    PageBreak(),
]

# References are outside the main page count.
story += [
    para("References", "H1x"),
    para(
        "1. Le, Hoai Nam, et al. “Concrete400: A Multi-Task Pixel-Level Crack Dataset from "
        "Urban Infrastructure in Vietnam.” <i>Data in Brief</i> (2026). "
        "https://doi.org/10.1016/j.dib.2026.113246.<br/>"
        "2. Concrete400 Dataset. Zenodo record 21193945. "
        "https://zenodo.org/records/21193945. License: CC BY 4.0.<br/>"
        "3. CrackForest Dataset. https://github.com/cuilimeng/CrackForest-dataset. "
        "Follow the dataset's non-commercial research-use terms.<br/>"
        "4. OpenCV documentation, image-processing APIs. https://docs.opencv.org/.<br/>"
        "5. CSE281 Course Project Specification, supplied course PDF.<br/>"
        "6. Project team milestones 1–3, supplied checkpoint PDFs.",
    ),
    PageBreak(),
]

# Appendix is excluded from the main body count.
story += [
    para("Appendix: reproducibility and artifact map", "H1x"),
    para(
        "Configs: configs/baseline_1.json, baseline_2.json, pipeline_a.json, "
        "pipeline_b.json, pipeline_c.json and final.json. Core code: src/. Final test "
        "summaries: experiments/test_summary.csv and test_per_image_metrics.csv. Stage "
        "timings: experiments/test_stage_times.csv. Failure examples and intermediate "
        "stages: experiments/failures/. NumPy/library checks: "
        "experiments/hand_worked_examples.csv. Experiment log: "
        "experiments/experiment_log.csv with run ID, UTC date, author, split, pipeline, "
        "stage, method, parameters, seed, timing and metric fields.",
    ),
    para("Run commands", "H2x"),
    para(
        "Windows application: .\\run-project.ps1. Automated checks: "
        "python -m unittest discover -s tests -v. Full Concrete400 suite: "
        "python experiments/run_required_experiments.py. External generalization: "
        "python -m experiments.run_generalization. CLI image run: "
        "python -m src.run_pipeline path/to/image.jpg --method \"Baseline 1\". "
        "The scripts require the pinned dependencies and local dataset files described "
        "in README.md.",
    ),
]

doc = SimpleDocTemplate(
    str(OUT), pagesize=A4, rightMargin=19 * mm, leftMargin=19 * mm,
    topMargin=16 * mm, bottomMargin=21 * mm,
    title="CSE281 Final Project Report",
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
