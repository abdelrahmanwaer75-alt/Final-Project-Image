# CSE281 project requirements audit

Compared against `CSE281_Course_Project_Specification.pdf` (11 pages). This audit
separates repository evidence from work that needs the team or an external course
service.

## Implemented in the repository

| Area | Evidence |
|---|---|
| Problem, paired data and fixed split | Concrete400 has 379 image/mask pairs; seed 42 gives 265 Development and 114 Test images. The dataset source and CC BY 4.0 license are cited. |
| Baselines and pipelines | Two required baselines and three configured pipelines are in `configs/`; stage types and value ranges are recorded. |
| Processing and comparisons | Enhancement, restoration under four noise families, DFT filters, edge/threshold methods and morphology studies are present in `python/src/` and `experiments/`. OpenCV is used for library comparisons. |
| Reproducible studies | `experiments/results/` holds the run log (27,645 rows), 133 tuning rows, seven ablations, the noise-robustness and restoration summaries (720 noise runs) and the per-image Test metrics, all produced by `python -m experiments.scripts.run_required_experiments`. |
| Test evaluation and failures | Per-image metrics cover five methods and 114 Test images; worst-case/category files and failure examples are present. |
| Runnable code and demo | CLI, Windows launcher and local HTML/CSS/JS interface are present. The interface supports one, multiple, or folder-selected images. |
| Bonus evidence | CI workflow and tests, separate CFD generalization results, and measured lossless RLE results are present. |
| Report and presentation | `report/` holds the final report source, `CSE281_Final_Report_Concrete_Crack.docx`, with the block diagram as Figure 3 and every results table traced to the CSVs under `experiments/results/`. No PDF export and no slide deck are committed yet. |

The HTTP and processing tests pass **18/18**. They verify the page, static frontend assets, processing
endpoint and lazy-loaded stage previews. The launcher starts the server in its
PowerShell window and now opens the browser after the server binds its address.

## Items still needing evidence or team action

| Item | What is missing | Specification |
|---|---|---|
| Pipeline block diagram | Resolved: `docs/pipeline-block-diagram.svg` is drawn from the configs and appears in the report as Figure 3 with the type and value range between stages. | p. 5 |
| Colab runtime target | Per-image and per-stage timings are logged locally, but there is no recorded run of the full Test set on a free Google Colab CPU. Run it there and save the total runtime. | pp. 2, 6 |
| Individual contributions | Milestones record proposed roles. They do not prove that every member wrote two NumPy operations and ran an experiment. Confirm those contributions and link them to commits/experiment records. | p. 7 |
| Commit history and release | Git history currently shows three distinct author names for a five-person team; current workspace changes are not committed, and no `v1.0` tag exists. Each member must make meaningful commits under their own account and the team must tag the final commit. | pp. 7, 9–10 |
| Canvas demo and defense | The repository has no Canvas demo link/evidence. Confirm the team shared an accessible demo there; the unseen-image/failure-case demonstration and individual Q&A remain course-session actions. | pp. 10–11 |
| Report page quality | The report is a Word document; export the PDF from it for submission so the page quality is whatever Word produces, rather than a rebuilt raster page. | p. 9 |
| Rebuild tooling | The slide-deck build helper is not in the repository; the deck has to be built from the report sections. | pp. 9, 11 |

The source has OpenCV comparison coverage; `scikit-image` is now pinned in
`requirements.txt` to match the stated framework. Public hosting is optional for the
bonus; CI, second-dataset evaluation and compression already provide bonus evidence.

## Reproduction

From PowerShell in the repository root:

```powershell
.\run-project.ps1
.\run-project.ps1 -RunTests -NoBrowser
.\run-project.ps1 -RunExperiments
.\run-project.ps1 -RunGeneralization
```

Use `-DownloadData` with an experiment option if its dataset is absent. Press
`Ctrl+C` in the launcher window to stop the local server.
