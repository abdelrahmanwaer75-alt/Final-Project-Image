"""Build a vector block diagram with stage data types and value ranges."""

from html import escape
from pathlib import Path


OUTPUT = Path(__file__).with_name("pipeline-block-diagram.svg")
BOX_WIDTH = 188
BOX_HEIGHT = 100
GAP = 20
LEFT = 320
ROW_TOP = 154
ROW_GAP = 164

COLORS = {
    "input": ("#e7edf1", "#526471"),
    "gray": ("#dceee5", "#176b4b"),
    "segment": ("#e4edff", "#2b5ea8"),
    "morph": ("#fff0dc", "#9a5c12"),
    "measure": ("#183b32", "#ffffff"),
}

PIPELINES = [
    (
        "Baseline 1",
        "Required raw threshold baseline",
        [
            ("Input image", "RGB uint8", "0–255", "input"),
            ("Grayscale", "Grayscale uint8", "0–255", "gray"),
            ("Inverse threshold 127", "Binary uint8", "{0,1}", "segment"),
            ("Measure components", "Area · count", "Bounding boxes", "measure"),
        ],
    ),
    (
        "Baseline 2",
        "Otsu plus one 3×3 opening",
        [
            ("Input image", "RGB uint8", "0–255", "input"),
            ("Grayscale", "Grayscale uint8", "0–255", "gray"),
            ("Inverse Otsu", "Binary uint8", "{0,1}", "segment"),
            ("Opening 3×3", "Binary uint8", "{0,1}", "morph"),
            ("Measure components", "Area · count", "Bounding boxes", "measure"),
        ],
    ),
    (
        "Pipeline A",
        "Local contrast, smoothing, global threshold",
        [
            ("Input image", "RGB uint8", "0–255", "input"),
            ("Grayscale", "Grayscale uint8", "0–255", "gray"),
            ("CLAHE", "Grayscale uint8", "0–255", "gray"),
            ("Gaussian 5×5", "Grayscale uint8", "0–255", "gray"),
            ("Inverse Otsu", "Binary uint8", "{0,1}", "segment"),
            ("Measure components", "Area · count", "Bounding boxes", "measure"),
        ],
    ),
    (
        "Pipeline B (C=33)",
        "Median, CLAHE, adaptive threshold, closing",
        [
            ("Input image", "RGB uint8", "0–255", "input"),
            ("Grayscale", "Grayscale uint8", "0–255", "gray"),
            ("Median 5×5", "Grayscale uint8", "0–255", "gray"),
            ("CLAHE", "Grayscale uint8", "0–255", "gray"),
            ("Adaptive Gaussian", "Binary uint8", "{0,1}", "segment"),
            ("Closing 3×3", "Binary uint8", "{0,1}", "morph"),
            ("Measure components", "Area · count", "Bounding boxes", "measure"),
        ],
    ),
    (
        "Pipeline C",
        "Black-hat, threshold, morphological refinement",
        [
            ("Input image", "RGB uint8", "0–255", "input"),
            ("Grayscale", "Grayscale uint8", "0–255", "gray"),
            ("Black-hat 9×9", "Grayscale uint8", "0–255", "gray"),
            ("Otsu threshold", "Binary uint8", "{0,1}", "segment"),
            ("Closing 3×3", "Binary uint8", "{0,1}", "morph"),
            (
                "Hole-fill + area filter",
                "Remove objects <20 px",
                "Binary uint8 {0,1}",
                "morph",
            ),
            ("Measure components", "Area · count", "Bounding boxes", "measure"),
        ],
    ),
]


def stage_box(x: int, y: int, stage: tuple[str, str, str, str]) -> str:
    title, first, second, kind = stage
    fill, text_color = COLORS[kind]
    return "\n".join(
        [
            f'<rect x="{x}" y="{y}" width="{BOX_WIDTH}" '
            f'height="{BOX_HEIGHT}" rx="12" fill="{fill}"/>',
            f'<text x="{x + 12}" y="{y + 28}" class="stage" '
            f'fill="{text_color}">'
            f"{escape(title)}</text>",
            f'<text x="{x + 12}" y="{y + 58}" class="type" '
            f'fill="{text_color}">{escape(first)}</text>',
            f'<text x="{x + 12}" y="{y + 80}" class="range" '
            f'fill="{text_color}">{escape(second)}</text>',
        ]
    )


def build_svg() -> str:
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 1010" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Concrete crack segmentation pipeline block diagrams</title>',
        '<desc id="desc">Five pipelines from RGB image input through typed processing '
        'stages to component measurements.</desc>',
        '<rect width="1800" height="1010" fill="#f5f8f6"/>',
        '<style>text{font-family:Arial,Segoe UI,sans-serif;fill:#19352c}'
        '.title{font-size:30px;font-weight:700}.subtitle{font-size:15px;fill:#5b6d64}'
        '.rowtitle{font-size:18px;font-weight:700}.rowsub{font-size:12px;fill:#65756d}'
        '.stage{font-size:14px;font-weight:700}.type,.range{font-size:12px}'
        '.note{font-size:13px;fill:#47584f}</style>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" '
        'refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" '
        'fill="#81948a"/></marker></defs>',
        '<text x="40" y="52" class="title">Concrete crack segmentation</text>',
        '<text x="40" y="80" class="subtitle">Stage-by-stage data types and ranges '
        'for the configured baselines and pipelines</text>',
    ]

    for row_index, (name, description, stages) in enumerate(PIPELINES):
        y = ROW_TOP + row_index * ROW_GAP
        elements.extend(
            [
                f'<text x="40" y="{y + 38}" class="rowtitle">'
                f"{escape(name)}</text>",
                f'<text x="40" y="{y + 62}" class="rowsub">'
                f"{escape(description)}</text>",
            ]
        )
        for index, stage in enumerate(stages):
            x = LEFT + index * (BOX_WIDTH + GAP)
            elements.append(stage_box(x, y, stage))
            if index < len(stages) - 1:
                start_x = x + BOX_WIDTH + 3
                end_x = x + BOX_WIDTH + GAP - 5
                mid_y = y + BOX_HEIGHT / 2
                elements.append(
                    f'<line x1="{start_x}" y1="{mid_y}" x2="{end_x}" '
                    f'y2="{mid_y}" stroke="#81948a" stroke-width="2" '
                    'marker-end="url(#arrow)"/>'
                )

    elements.extend(
        [
            '<line x1="40" y1="963" x2="1760" y2="963" '
            'stroke="#d5e0d9"/>',
            '<text x="40" y="987" class="note">Masks are uint8 {0,1} '
            'through segmentation and measurement; the displayed/downloaded mask '
            'is uint8 {0,255}. Areas and boxes are measured in pixels.</text>',
            '</svg>',
        ]
    )
    return "\n".join(elements)


if __name__ == "__main__":
    OUTPUT.write_text(build_svg(), encoding="utf-8")
    print(OUTPUT)
