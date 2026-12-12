(() => {
  "use strict";

  const MAX_FILES = 500;
  const MAX_FILE_BYTES = 12 * 1024 * 1024;
  const IMAGE_EXTENSION = /\.(png|jpe?g|bmp|tif{1,2})$/i;
  const inputByMode = {
    single: document.querySelector("#single-input"),
    multiple: document.querySelector("#multiple-input"),
    folder: document.querySelector("#folder-input"),
  };
  const runButton = document.querySelector("#run-button");
  const cancelButton = document.querySelector("#cancel-button");
  const clearButton = document.querySelector("#clear-button");
  const results = document.querySelector("#results");
  const status = document.querySelector("#status");
  const filesByKey = new Map();
  let activeController = null;
  let cancelRequested = false;
  let batchRunning = false;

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

  for (const [mode, input] of Object.entries(inputByMode)) {
    document
      .querySelector(`[data-picker="${mode}"]`)
      .addEventListener("click", () => input.click());
    input.addEventListener("change", () =>
      updateSelection([...input.files], true),
    );
  }

  const dropZone = document.querySelector("#drop-zone");
  dropZone.addEventListener("click", () => inputByMode.multiple.click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      inputByMode.multiple.click();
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

  clearButton.addEventListener("click", () => {
    if (activeController) return;
    filesByKey.clear();
    for (const input of Object.values(inputByMode)) input.value = "";
    document.querySelector("#selected-count").textContent = "0";
    document.querySelector("#selection-message").textContent =
      "Choose a source above to get started.";
    document.querySelector("#selected-list").replaceChildren();
    document.querySelector("#empty-state").hidden = false;
    document.querySelector("#progress-wrap").hidden = true;
    document.querySelector("#results-summary").textContent =
      "Waiting for images";
    results.replaceChildren();
    runButton.disabled = true;
    cancelButton.hidden = true;
    cancelButton.disabled = false;
    setStatus("");
  });
})();
