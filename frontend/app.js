(() => {
  "use strict";

  const MAX_FILES = 500;
  const MAX_FILE_BYTES = 12 * 1024 * 1024;
  const IMAGE_EXTENSION = /\.(png|jpe?g|bmp|tif{1,2})$/i;
  const imageInput = document.querySelector("#image-input");
  const runButton = document.querySelector("#run-button");
  const cancelButton = document.querySelector("#cancel-button");
  const clearButton = document.querySelector("#clear-button");
  let results = document.querySelector("#results");
  const inspectionResults = results;
  const datasetResults = document.querySelector("#dataset-results");
  let inspectionSummary = "Waiting for images";
  let datasetSummary = "Waiting for images";
  const status = document.querySelector("#status");
  const filesByKey = new Map();
  let activeController = null;
  let cancelRequested = false;
  let batchRunning = false;
  const inspectModeButton = document.querySelector("#inspect-mode");
  const datasetModeButton = document.querySelector("#dataset-mode");
  const inspectionControls = document.querySelector("#inspection-controls");
  const datasetControls = document.querySelector("#dataset-controls");
  const datasetImageInput = document.querySelector("#dataset-images-input");
  const datasetMaskInput = document.querySelector("#dataset-masks-input");
  const datasetRunButton = document.querySelector("#dataset-run-button");
  const datasetCancelButton = document.querySelector("#dataset-cancel-button");
  const datasetStatus = document.querySelector("#dataset-status");
  const datasetImageFiles = new Map();
  const datasetMaskFiles = new Map();
  let datasetActiveController = null;
  let datasetCancelRequested = false;
  let datasetBatchRunning = false;
  let datasetPreviewUrl = null;

  function fileKey(file) {
    return file.webkitRelativePath || file.name;
  }

  function isSupportedImage(file) {
    return IMAGE_EXTENSION.test(file.name);
  }

  function setStatus(message, isError = false) {
    status.textContent = message;
    status.classList.toggle("error", isError);
  }

  function setDatasetStatus(message, isError = false) {
    datasetStatus.textContent = message;
    datasetStatus.classList.toggle("error", isError);
  }

  function releaseDatasetPreview() {
    if (!datasetPreviewUrl) return;
    URL.revokeObjectURL(datasetPreviewUrl);
    datasetPreviewUrl = null;
  }

  function updateSelection(files, replace = false) {
    if (replace) filesByKey.clear();
    let ignored = 0;
    for (const file of files) {
      if (!isSupportedImage(file)) {
        ignored += 1;
        continue;
      }
      filesByKey.set(fileKey(file), file);
    }

    const entries = [...filesByKey.entries()];
    const counter = document.querySelector("#selected-count");
    const message = document.querySelector("#selection-message");
    const list = document.querySelector("#selected-list");
    counter.textContent = String(entries.length);
    list.replaceChildren();
    for (const [key] of entries.slice(0, 8)) {
      const item = document.createElement("li");
      item.textContent = key;
      item.title = key;
      list.append(item);
    }
    if (entries.length > 8) {
      const more = document.createElement("li");
      more.textContent = `and ${entries.length - 8} more image${entries.length - 8 === 1 ? "" : "s"}`;
      list.append(more);
    }
    if (!entries.length) {
      message.textContent = ignored
        ? "No supported image files were found."
        : "Choose a source above to get started.";
    } else {
      message.textContent = `${entries.length} image${entries.length === 1 ? "" : "s"} ready${ignored ? ` · ${ignored} unsupported file${ignored === 1 ? "" : "s"} skipped` : ""}.`;
    }

    runButton.disabled = entries.length === 0 || entries.length > MAX_FILES;
    if (entries.length > MAX_FILES) {
      message.textContent = `Please select no more than ${MAX_FILES} images per run.`;
    }
    setStatus("");
  }

  for (const mode of ["single", "multiple", "folder"]) {
    // Selection modes share one input and one queue. Each new pick is added
    // to the queue, with duplicate relative paths replacing earlier entries.
    document.querySelector(`[data-picker="${mode}"]`).addEventListener("click", () => {
      imageInput.multiple = mode !== "single";
      imageInput.webkitdirectory = mode === "folder";
      if (mode === "folder") imageInput.setAttribute("directory", "");
      else imageInput.removeAttribute("directory");
      imageInput.click();
    });
  }
  imageInput.addEventListener("change", () => {
    updateSelection([...imageInput.files], false);
    imageInput.value = "";
  });

  const dropZone = document.querySelector("#drop-zone");
  dropZone.addEventListener("click", () => {
    imageInput.multiple = true;
    imageInput.webkitdirectory = false;
    imageInput.removeAttribute("directory");
    imageInput.click();
  });
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      imageInput.multiple = true;
      imageInput.webkitdirectory = false;
      imageInput.removeAttribute("directory");
      imageInput.click();
    }
  });
  for (const eventName of ["dragenter", "dragover"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("drag");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("drag");
    });
  }
  dropZone.addEventListener("drop", (event) => {
    const dropped = [...event.dataTransfer.files];
    updateSelection(dropped, false);
  });

  function makeFigure(src, title, className = "") {
    const figure = document.createElement("figure");
    if (className) figure.className = className;
    const image = document.createElement("img");
    image.src = src;
    image.alt = title;
    image.loading = "lazy";
    const caption = document.createElement("figcaption");
    caption.textContent = title;
    figure.append(image, caption);
    return { figure, caption };
  }

  function addMetric(container, label, value) {
    const box = document.createElement("div");
    box.className = "metric";
    const name = document.createElement("span");
    name.textContent = label;
    const number = document.createElement("strong");
    number.textContent = value;
    box.append(name, number);
    container.append(box);
  }

  function addComponentTable(container, objects) {
    const scroll = document.createElement("div");
    scroll.className = "table-scroll";
    const table = document.createElement("table");
    table.className = "component-table";
    const headings = ["Area (px)", "X", "Y", "Width", "Height"];
    const head = document.createElement("thead");
    const headerRow = document.createElement("tr");
    for (const label of headings) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      headerRow.append(cell);
    }
    head.append(headerRow);
    const body = document.createElement("tbody");
    const largest = [...objects].sort((a, b) => b.area - a.area).slice(0, 10);
    if (!largest.length) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = headings.length;
      cell.textContent = "No foreground components detected.";
      row.append(cell);
      body.append(row);
    } else {
      for (const item of largest) {
        const row = document.createElement("tr");
        for (const value of [
          item.area,
          item.x,
          item.y,
          item.width,
          item.height,
        ]) {
          const cell = document.createElement("td");
          cell.textContent = Number(value).toLocaleString();
          row.append(cell);
        }
        body.append(row);
      }
    }
    table.append(head, body);
    scroll.append(table);
    container.append(scroll);
  }

  function addDownloads(container, file, data) {
    const row = document.createElement("div");
    row.className = "download-row";
    const stem = file.name.replace(/\.[^.]+$/, "");
    for (const [label, source, suffix] of [
      ["Download mask", data.mask, "mask"],
      ["Download overlay", data.overlay, "overlay"],
    ]) {
      const link = document.createElement("a");
      link.className = "download-link";
      link.href = source;
      link.download = `${stem}_${suffix}.png`;
      link.textContent = label;
      row.append(link);
    }
    container.append(row);
  }

  function createResultCard(file, method, index, total) {
    const card = document.createElement("article");
    card.className = "result-card";
    const header = document.createElement("div");
    header.className = "result-card-header";
    const title = document.createElement("h3");
    title.textContent = `${index}. ${fileKey(file)}`;
    const methodLabel = document.createElement("span");
    methodLabel.className = "result-method";
    methodLabel.textContent = `${method} · ${index}/${total}`;
    header.append(title, methodLabel);
    const body = document.createElement("div");
    body.className = "result-body";
    const loading = document.createElement("p");
    loading.className = "muted";
    loading.textContent = "Waiting to process…";
    body.append(loading);
    card.append(header, body);
    results.append(card);
    return { card, body };
  }

  function fillResult(cardBody, file, method, data) {
    cardBody.replaceChildren();
    const m = data.measurements;
    const metrics = document.createElement("div");
    metrics.className = "metrics";
    addMetric(
      metrics,
      "Predicted crack pixels",
      Number(m.crack_pixel_count).toLocaleString(),
    );
    addMetric(
      metrics,
      "Predicted area",
      `${(100 * m.crack_area_fraction).toFixed(2)}%`,
    );
    addMetric(
      metrics,
      "Connected regions",
      Number(m.object_count).toLocaleString(),
    );
    addMetric(
      metrics,
      "Processing time",
      `${data.processing_time_ms.toFixed(2)} ms`,
    );

    const images = document.createElement("div");
    images.className = "image-grid";
    for (const [source, label] of [
      [data.original, "Original image"],
      [data.mask, "Predicted binary mask"],
      [data.overlay, "Prediction overlay"],
    ]) {
      images.append(makeFigure(source, label).figure);
    }

    const heading = document.createElement("h4");
    heading.className = "subsection-title";
    heading.textContent = "Largest predicted components";
    const tableArea = document.createElement("div");
    addComponentTable(tableArea, m.objects || []);

    const stages = document.createElement("details");
    stages.className = "stage-disclosure";
    const summary = document.createElement("summary");
    summary.textContent = `Load processing stages (${data.stage_count})`;
    stages.append(summary);
    stages.addEventListener("toggle", async () => {
      if (!stages.open || stages.dataset.loaded === "true") return;
      if (batchRunning) {
        stages.open = false;
        setStatus("Stage previews load after the image queue finishes.");
        return;
      }
      summary.textContent = "Loading stage previews…";
      stages.dataset.loaded = "loading";
      try {
        const response = await fetch(
          `/api/process?method=${encodeURIComponent(method)}&include_stages=1`,
          {
            method: "POST",
            headers: { "Content-Type": file.type || "application/octet-stream" },
            body: file,
          },
        );
        const stageData = await response.json();
        if (!response.ok) {
          throw new Error(stageData.error || "Could not load stage previews.");
        }
        const stageGrid = document.createElement("div");
        stageGrid.className = "stage-grid";
        for (const stage of stageData.stages) {
          const { figure, caption } = makeFigure(stage.image, "", "stage");
          caption.className = "stage-caption";
          const name = document.createElement("span");
          name.textContent = stage.name;
          const time = document.createElement("span");
          time.textContent = `${stage.time_ms.toFixed(2)} ms`;
          caption.replaceChildren(name, time);
          stageGrid.append(figure);
        }
        summary.textContent = `Processing stages (${stageData.stages.length})`;
        stages.append(stageGrid);
        stages.dataset.loaded = "true";
      } catch (error) {
        summary.textContent = "Could not load stages — click to retry";
        stages.dataset.loaded = "false";
        setStatus(error.message || "Could not load stage previews.", true);
      }
    });
    cardBody.append(metrics, images);
    addDownloads(cardBody, file, data);
    cardBody.append(heading, tableArea, stages);
  }

  async function processOne(file, method, index, total) {
    const { body } = createResultCard(file, method, index, total);
    const loading = body.querySelector("p");
    loading.textContent = file.size > MAX_FILE_BYTES ? "" : "Processing…";
    if (file.size > MAX_FILE_BYTES) {
      const message = document.createElement("p");
      message.className = "result-error";
      message.textContent =
        "This image exceeds the 12 MB per-image upload limit.";
      body.replaceChildren(message);
      return true;
    }
    activeController = new AbortController();
    try {
      const response = await fetch(
        `/api/process?method=${encodeURIComponent(method)}`,
        {
          method: "POST",
          headers: { "Content-Type": file.type || "application/octet-stream" },
          body: file,
          signal: activeController.signal,
        },
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Processing failed.");
      fillResult(body, file, method, data);
      return true;
    } catch (error) {
      if (error.name === "AbortError") {
        loading.textContent = "Cancelled before this image finished.";
        return false;
      }
      body.replaceChildren();
      const message = document.createElement("p");
      message.className = "result-error";
      message.textContent =
        error.message || "This image could not be processed.";
      body.append(message);
      return true;
    } finally {
      activeController = null;
    }
  }

  runButton.addEventListener("click", async () => {
    const files = [...filesByKey.values()];
    if (!files.length) {
      setStatus("Choose at least one image first.", true);
      return;
    }
    results.replaceChildren();
    document.querySelector("#empty-state").hidden = true;
    const progressWrap = document.querySelector("#progress-wrap");
    const progress = document.querySelector("#progress-bar");
    const progressLabel = document.querySelector("#progress-label");
    const progressCount = document.querySelector("#progress-count");
    const summary = document.querySelector("#results-summary");
    const method = document.querySelector("#method").value;
    progressWrap.hidden = false;
    progress.max = files.length;
    progress.value = 0;
    runButton.disabled = true;
    cancelButton.hidden = false;
    cancelRequested = false;
    batchRunning = true;
    setStatus(
      "Processing images in order. Results will appear below by filename.",
    );

    let completed = 0;
    let failed = 0;
    for (let i = 0; i < files.length; i += 1) {
      if (cancelRequested) break;
      const file = files[i];
      progressLabel.textContent = `Processing ${fileKey(file)}`;
      progressCount.textContent = `${i + 1} / ${files.length}`;
      const continued = await processOne(file, method, i + 1, files.length);
      if (!continued) break;
      const card = results.lastElementChild;
      if (card.querySelector(".result-error")) failed += 1;
      completed += 1;
      progress.value = completed;
    }

    batchRunning = false;
    const wasCancelled = cancelRequested;
    progressLabel.textContent = wasCancelled
      ? "Processing stopped"
      : "Processing complete";
    progressCount.textContent = `${completed} / ${files.length}`;
    summary.textContent = `${completed} processed${failed ? ` · ${failed} failed` : ""}${wasCancelled ? " · cancelled" : ""}`;
    inspectionSummary = summary.textContent;
    setStatus(
      wasCancelled
        ? "Processing cancelled. Completed results are kept above."
        : `Finished ${completed} of ${files.length} images${failed ? `; ${failed} failed` : ""}.`,
      failed > 0,
    );
    cancelButton.hidden = true;
    cancelButton.disabled = false;
    runButton.disabled = filesByKey.size === 0;
  });

  cancelButton.addEventListener("click", () => {
    cancelRequested = true;
    if (activeController) activeController.abort();
    cancelButton.disabled = true;
  });

  function datasetPathKey(file) {
    const parts = (file.webkitRelativePath || file.name)
      .replaceAll("\\", "/")
      .split("/");
    if (parts.length > 1) parts.shift();
    return parts.join("/").replace(/\.[^.]+$/, "").toLowerCase();
  }

  function datasetStem(file) {
    return file.name.replace(/\.[^.]+$/, "").toLowerCase();
  }

  function buildDatasetPairs() {
    const masksByPath = new Map();
    const masksByStem = new Map();
    for (const mask of datasetMaskFiles.values()) {
      masksByPath.set(datasetPathKey(mask), mask);
      const stem = datasetStem(mask);
      if (!masksByStem.has(stem)) masksByStem.set(stem, []);
      masksByStem.get(stem).push(mask);
    }
    const pairs = [];
    const missing = [];
    for (const image of datasetImageFiles.values()) {
      const key = datasetPathKey(image);
      let mask = masksByPath.get(key);
      if (!mask) {
        const candidates = masksByStem.get(datasetStem(image)) || [];
        if (candidates.length === 1) mask = candidates[0];
      }
      if (mask) pairs.push({ image, mask, key });
      else missing.push(image.webkitRelativePath || image.name);
    }
    return { pairs, missing };
  }

  function refreshDatasetSelection() {
    const imageCount = datasetImageFiles.size;
    const maskCount = datasetMaskFiles.size;
    document.querySelector("#dataset-image-count").textContent =
      `${imageCount} image${imageCount === 1 ? "" : "s"}`;
    document.querySelector("#dataset-mask-count").textContent =
      `${maskCount} mask${maskCount === 1 ? "" : "s"}`;
    const { pairs, missing } = buildDatasetPairs();
    const message = document.querySelector("#dataset-selection-message");
    if (!imageCount || !maskCount) {
      message.textContent = "Select both folders to pair images with their reference masks.";
      datasetRunButton.disabled = true;
    } else {
      message.textContent = `${pairs.length} matched pair${pairs.length === 1 ? "" : "s"}${missing.length ? ` · ${missing.length} image${missing.length === 1 ? "" : "s"} without a matching mask` : ""}.`;
      datasetRunButton.disabled = pairs.length === 0 || pairs.length > MAX_FILES;
      if (pairs.length > MAX_FILES) {
        message.textContent = `Please select no more than ${MAX_FILES} matched pairs per run.`;
      }
    }
  }

  function openDatasetPicker(input, mode) {
    input.multiple = mode !== "single";
    input.webkitdirectory = mode === "folder";
    if (mode === "folder") input.setAttribute("directory", "");
    else input.removeAttribute("directory");
    input.click();
  }
  for (const button of document.querySelectorAll("[data-dataset-picker]")) {
    button.addEventListener("click", () => {
      const [kind, mode] = button.dataset.datasetPicker.split(":");
      openDatasetPicker(kind === "images" ? datasetImageInput : datasetMaskInput, mode);
    });
  }
  datasetImageInput.addEventListener("change", () => {
    for (const file of datasetImageInput.files) {
      if (isSupportedImage(file)) datasetImageFiles.set(datasetPathKey(file), file);
    }
    datasetImageInput.value = "";
    refreshDatasetSelection();
  });
  datasetMaskInput.addEventListener("change", () => {
    for (const file of datasetMaskInput.files) {
      if (isSupportedImage(file)) datasetMaskFiles.set(datasetPathKey(file), file);
    }
    datasetMaskInput.value = "";
    refreshDatasetSelection();
  });

  async function showFrozenMethod() {
    try {
      const response = await fetch("/api/info");
      const data = await response.json();
      document.querySelector("#frozen-method").textContent =
        data.frozen_method || "Baseline 1";
    } catch {
      document.querySelector("#frozen-method").textContent = "Baseline 1";
    }
  }
  showFrozenMethod();

  function setWorkspaceMode(mode) {
    if (batchRunning || datasetBatchRunning) return;
    const isDataset = mode === "dataset";
    results = isDataset ? datasetResults : inspectionResults;
    inspectionControls.hidden = isDataset;
    datasetControls.hidden = !isDataset;
    inspectModeButton.classList.toggle("active", !isDataset);
    datasetModeButton.classList.toggle("active", isDataset);
    inspectModeButton.setAttribute("aria-pressed", String(!isDataset));
    datasetModeButton.setAttribute("aria-pressed", String(isDataset));
    inspectionResults.hidden = isDataset;
    datasetResults.hidden = !isDataset;
    document.querySelector("#progress-wrap").hidden = true;
    document.querySelector("#empty-state").hidden = results.childElementCount > 0;
    document.querySelector("#results-summary").textContent = isDataset
      ? datasetSummary
      : inspectionSummary;
    document.querySelector("#results-title").textContent = isDataset
      ? "Dataset evaluation"
      : "Your inspection";
    document.querySelector("#empty-state h3").textContent = isDataset
      ? "Start with a labeled image pair"
      : "Start with a concrete photo";
    document.querySelector("#empty-state p").textContent = isDataset
      ? "Results for each matching image and mask pair will appear here."
      : "Results for each image will appear here, grouped by filename.";
  }
  inspectModeButton.addEventListener("click", () => setWorkspaceMode("inspect"));
  datasetModeButton.addEventListener("click", () => setWorkspaceMode("dataset"));

  function csvCell(value) {
    const text = value == null ? "" : String(value);
    return `"${text.replaceAll('"', '""')}"`;
  }

  function mean(rows, key) {
    const values = rows.map((row) => Number(row[key])).filter(Number.isFinite);
    return values.length
      ? values.reduce((sum, value) => sum + value, 0) / values.length
      : 0;
  }

  function populationStd(rows, key, average) {
    const values = rows.map((row) => Number(row[key])).filter(Number.isFinite);
    if (!values.length) return 0;
    return Math.sqrt(
      values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
        values.length,
    );
  }

  function addDatasetTable(container, rows, errors) {
    const wrapper = document.createElement("div");
    wrapper.className = "dataset-table-wrap";
    const table = document.createElement("table");
    table.className = "dataset-table";
    const columns = ["Image", "IoU", "Precision", "Recall", "F1", "Process ms", "RLE ratio", "Lossless"];
    const thead = document.createElement("thead");
    const header = document.createElement("tr");
    for (const title of columns) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = title;
      header.append(th);
    }
    thead.append(header);
    const tbody = document.createElement("tbody");
    for (const row of rows) {
      const tr = document.createElement("tr");
      const values = [
        row.path,
        Number(row.iou).toFixed(4),
        Number(row.precision).toFixed(4),
        Number(row.recall).toFixed(4),
        Number(row.f1).toFixed(4),
        Number(row.processing_time_ms).toFixed(2),
        `${Number(row.rle.compression_ratio).toFixed(2)}×`,
        row.rle.lossless ? "Yes" : "No",
      ];
      for (const value of values) {
        const td = document.createElement("td");
        td.textContent = value;
        td.title = String(value);
        tr.append(td);
      }
      tbody.append(tr);
    }
    for (const error of errors) {
      const tr = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = error.path;
      const message = document.createElement("td");
      message.colSpan = columns.length - 1;
      message.textContent = error.message;
      tr.append(name, message);
      tbody.append(tr);
    }
    table.append(thead, tbody);
    wrapper.append(table);
    container.append(wrapper);
  }

  function renderDatasetReport(rows, errors, preview) {
    releaseDatasetPreview();
    results.replaceChildren();
    const report = document.createElement("article");
    report.className = "dataset-report";
    const title = document.createElement("h3");
    title.textContent = `Frozen method: ${rows[0]?.method || "Baseline 1"}`;
    report.append(title);
    const metrics = document.createElement("div");
    metrics.className = "metrics";
    const meanIou = mean(rows, "iou");
    addMetric(metrics, "Matched pairs", rows.length.toLocaleString());
    addMetric(metrics, "Mean IoU", meanIou.toFixed(4));
    addMetric(metrics, "IoU standard deviation", populationStd(rows, "iou", meanIou).toFixed(4));
    addMetric(metrics, "Mean F1", mean(rows, "f1").toFixed(4));
    addMetric(metrics, "Mean process time", `${mean(rows, "processing_time_ms").toFixed(2)} ms`);
    addMetric(metrics, "Mean RLE ratio", `${mean(rows.map((row) => ({ ratio: row.rle.compression_ratio })), "ratio").toFixed(2)}×`);
    addMetric(metrics, "Lossless masks", `${rows.filter((row) => row.rle.lossless).length}/${rows.length}`);
    report.append(metrics);

    if (preview && preview.data.mask_preview) {
      const previewSection = document.createElement("section");
      previewSection.className = "dataset-preview";
      const previewTitle = document.createElement("h3");
      previewTitle.textContent = `Example pair: ${preview.path}`;
      const grid = document.createElement("div");
      grid.className = "image-grid";
      datasetPreviewUrl = URL.createObjectURL(preview.image);
      for (const [source, label] of [
        [datasetPreviewUrl, "Uploaded image"],
        [preview.data.mask_preview, "Predicted mask"],
        [preview.data.overlay_preview, "Overlay"],
      ]) {
        grid.append(makeFigure(source, label).figure);
      }
      previewSection.append(previewTitle, grid);
      report.append(previewSection);
    }

    const csvHeader = [
      "image", "mask", "method", "IoU", "precision", "recall", "F1",
      "processing_time_ms", "rle_raw_bytes", "rle_compressed_bytes",
      "rle_compression_ratio", "rle_lossless", "rle_encode_decode_ms", "error",
    ];
    const csvRows = [csvHeader.map(csvCell).join(",")];
    for (const row of rows) {
      csvRows.push([
        row.path, row.data.mask_name, row.data.method, row.data.iou,
        row.data.precision, row.data.recall, row.data.f1,
        row.data.processing_time_ms, row.data.rle.raw_bytes,
        row.data.rle.compressed_bytes, row.data.rle.compression_ratio,
        row.data.rle.lossless, row.data.rle.encode_decode_ms, "",
      ].map(csvCell).join(","));
    }
    for (const error of errors) {
      csvRows.push([error.path, "", "", "", "", "", "", "", "", "", "", "", "", error.message].map(csvCell).join(","));
    }
    const blob = new Blob([`\uFEFF${csvRows.join("\r\n")}`], { type: "text/csv;charset=utf-8" });
    const download = document.createElement("a");
    download.className = "download-link dataset-download";
    download.href = URL.createObjectURL(blob);
    download.addEventListener("click", () => {
      window.setTimeout(() => URL.revokeObjectURL(download.href), 1000);
    }, { once: true });
    download.download = "dataset_evaluation.csv";
    download.textContent = "Download per-image CSV";
    report.append(download);
    addDatasetTable(report, rows, errors);
    results.append(report);
    document.querySelector("#empty-state").hidden = true;
    document.querySelector("#results-summary").textContent =
      `${rows.length} evaluated · ${errors.length} failed`;
  }

  datasetRunButton.addEventListener("click", async () => {
    const { pairs, missing } = buildDatasetPairs();
    if (!pairs.length) {
      setDatasetStatus("Choose image and mask folders with matching filenames.", true);
      return;
    }
    if (pairs.length > MAX_FILES) {
      setDatasetStatus(`Please select no more than ${MAX_FILES} matched pairs.`, true);
      return;
    }
    results.replaceChildren();
    document.querySelector("#empty-state").hidden = true;
    const progressWrap = document.querySelector("#progress-wrap");
    const progress = document.querySelector("#progress-bar");
    const progressLabel = document.querySelector("#progress-label");
    const progressCount = document.querySelector("#progress-count");
    const summary = document.querySelector("#results-summary");
    const rows = [];
    const errors = missing.map((path) => ({ path, message: "No matching mask found." }));
    let preview = null;
    progressWrap.hidden = false;
    progress.max = pairs.length;
    progress.value = 0;
    datasetRunButton.disabled = true;
    datasetCancelButton.hidden = false;
    datasetCancelButton.disabled = false;
    datasetCancelRequested = false;
    datasetBatchRunning = true;
    inspectModeButton.disabled = true;
    datasetModeButton.disabled = true;
    setDatasetStatus("Evaluating pairs with the frozen method. No settings are tuned on this dataset.");

    let completed = 0;
    for (let index = 0; index < pairs.length; index += 1) {
      if (datasetCancelRequested) break;
      const pair = pairs[index];
      const path = pair.image.webkitRelativePath || pair.image.name;
      progressLabel.textContent = `Evaluating ${path}`;
      progressCount.textContent = `${index + 1} / ${pairs.length}`;
      if (pair.image.size > MAX_FILE_BYTES || pair.mask.size > MAX_FILE_BYTES) {
        errors.push({ path, message: "Image or mask exceeds the 12 MB per-file limit." });
      } else {
        const form = new FormData();
        form.append("image", pair.image, pair.image.name);
        form.append("mask", pair.mask, pair.mask.name);
        datasetActiveController = new AbortController();
        try {
          const previewQuery = index === 0 ? "?include_preview=1" : "";
          const response = await fetch(`/api/evaluate${previewQuery}`, {
            method: "POST",
            body: form,
            signal: datasetActiveController.signal,
          });
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || "Pair evaluation failed.");
          const row = { ...data, path, rle: data.rle, data };
          rows.push(row);
          if (index === 0 && data.mask_preview) preview = { image: pair.image, path, data };
        } catch (error) {
          if (error.name === "AbortError") {
            datasetCancelRequested = true;
            break;
          }
          errors.push({ path, message: error.message || "Pair evaluation failed." });
        } finally {
          datasetActiveController = null;
        }
      }
      completed += 1;
      progress.value = completed;
    }
    datasetBatchRunning = false;
    datasetCancelButton.hidden = true;
    datasetCancelButton.disabled = false;
    inspectModeButton.disabled = false;
    datasetModeButton.disabled = false;
    progressLabel.textContent = datasetCancelRequested ? "Evaluation stopped" : "Evaluation complete";
    progressCount.textContent = `${completed} / ${pairs.length}`;
    renderDatasetReport(rows, errors, preview);
    summary.textContent = `${rows.length} evaluated · ${errors.length} failed${datasetCancelRequested ? " · cancelled" : ""}`;
    datasetSummary = summary.textContent;
    setDatasetStatus(
      datasetCancelRequested
        ? `Stopped after ${completed} of ${pairs.length} pairs. Completed results are kept below.`
        : `Finished ${rows.length} of ${pairs.length} matched pairs${errors.length ? `; ${errors.length} failed or unmatched` : ""}.`,
      errors.length > 0,
    );
    refreshDatasetSelection();
  });

  datasetCancelButton.addEventListener("click", () => {
    datasetCancelRequested = true;
    if (datasetActiveController) datasetActiveController.abort();
    datasetCancelButton.disabled = true;
  });

  document.querySelector("#dataset-clear-button").addEventListener("click", () => {
    if (datasetBatchRunning) return;
    releaseDatasetPreview();
    datasetImageFiles.clear();
    datasetMaskFiles.clear();
    datasetImageInput.value = "";
    datasetMaskInput.value = "";
    document.querySelector("#dataset-image-count").textContent = "0 images";
    document.querySelector("#dataset-mask-count").textContent = "0 masks";
    document.querySelector("#dataset-selection-message").textContent =
      "Select both folders to pair images with their reference masks.";
    datasetRunButton.disabled = true;
    datasetResults.replaceChildren();
    document.querySelector("#progress-wrap").hidden = true;
    document.querySelector("#empty-state").hidden = false;
    document.querySelector("#results-summary").textContent = "Waiting for images";
    datasetSummary = "Waiting for images";
    setDatasetStatus("");
  });

  clearButton.addEventListener("click", () => {
    if (activeController || batchRunning || datasetBatchRunning) return;
    filesByKey.clear();
    imageInput.value = "";
    document.querySelector("#selected-count").textContent = "0";
    document.querySelector("#selection-message").textContent =
      "Choose a source above to get started.";
    document.querySelector("#selected-list").replaceChildren();
    document.querySelector("#empty-state").hidden = false;
    document.querySelector("#progress-wrap").hidden = true;
    document.querySelector("#results-summary").textContent =
      "Waiting for images";
    inspectionSummary = "Waiting for images";
    inspectionResults.replaceChildren();
    runButton.disabled = true;
    cancelButton.hidden = true;
    cancelButton.disabled = false;
    setStatus("");
  });
})();
