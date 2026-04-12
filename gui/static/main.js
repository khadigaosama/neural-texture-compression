/* ═══════════════════════════════════════════════════════════════
   Neural Texture Compression — Dashboard Logic
   ═══════════════════════════════════════════════════════════════ */

document.addEventListener("DOMContentLoaded", () => {
    // ─────────── Elements ───────────
    const dropZone      = document.getElementById("drop-zone");
    const fileInput     = document.getElementById("file-input");
    const loader        = document.getElementById("loader");
    const results       = document.getElementById("results");
    const uploadSection = document.getElementById("upload-section");
    const btnAnother    = document.getElementById("btn-upload-another");
    const btnReload     = document.getElementById("btn-reload-model");
    const statusDot     = document.getElementById("status-dot");
    const statusLabel   = document.getElementById("status-label");

    // ─────────── Boot: check model status ───────────
    fetchStatus();

    async function fetchStatus() {
        try {
            const res = await fetch("/api/status");
            const d   = await res.json();
            document.getElementById("val-device").textContent     = d.device || "—";
            document.getElementById("val-bottleneck").textContent = `16×16×${d.bottleneck}`;
            document.getElementById("val-vae").textContent        = d.use_vae ? "On" : "Off";
            document.getElementById("val-skip").textContent       = d.use_skip ? "On" : "Off";
            document.getElementById("val-attention").textContent  = d.use_attention ? "On" : "Off";

            if (d.model_loaded) {
                statusDot.className   = "status-dot online";
                statusLabel.textContent = d.checkpoint
                    ? `Model loaded · ${d.checkpoint.split("/").pop()}`
                    : "Model loaded (untrained)";
            } else {
                statusDot.className   = "status-dot warn";
                statusLabel.textContent = "No model loaded";
            }
        } catch {
            statusDot.className   = "status-dot warn";
            statusLabel.textContent = "Backend unreachable";
        }
    }

    // ─────────── Reload Model ───────────
    btnReload.addEventListener("click", async () => {
        btnReload.textContent = "Loading…";
        try {
            await fetch("/api/load-model", { method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({}) });
            await fetchStatus();
        } finally {
            btnReload.textContent = "⟳ Reload";
        }
    });

    // ─────────── Drag & Drop ───────────
    dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag-over"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", e => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    dropZone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => { if (fileInput.files.length) handleFile(fileInput.files[0]); });

    // ─────────── Upload Another ───────────
    btnAnother.addEventListener("click", () => {
        results.style.display       = "none";
        uploadSection.style.display = "";
        fileInput.value             = "";
    });

    // ─────────── Compress ───────────
    async function handleFile(file) {
        if (!file.type.startsWith("image/")) { alert("Please upload an image."); return; }

        uploadSection.style.display = "none";
        loader.style.display        = "";
        results.style.display       = "none";

        const formData = new FormData();
        formData.append("image", file);

        try {
            const res  = await fetch("/api/compress", { method: "POST", body: formData });
            const data = await res.json();

            if (data.error) { alert("Error: " + data.error); resetUI(); return; }

            populateResults(data);
            loader.style.display  = "none";
            results.style.display = "";
        } catch (err) {
            alert("Request failed: " + err.message);
            resetUI();
        }
    }

    function resetUI() {
        loader.style.display        = "none";
        uploadSection.style.display = "";
    }

    // ─────────── Populate Results ───────────
    function populateResults(data) {
        const m = data.metrics;
        const j = data.jpeg_metrics;

        // Metric cards
        setValue("mv-psnr", m.psnr);
        setValue("mv-ssim", m.ssim);
        setValue("mv-ratio", m.ratio);
        setValue("mv-time", m.decode_ms);

        // Metric bars (map to 0-100%)
        setBar("mf-psnr", Math.min(m.psnr / 45 * 100, 100));
        setBar("mf-ssim", m.ssim * 100);
        setBar("mf-ratio", Math.min(m.ratio / 50 * 100, 100));
        setBar("mf-time", Math.max(0, 100 - m.decode_ms));

        // Size bar
        const resLabel = m.original_resolution ? ` (${m.original_resolution})` : '';
        document.getElementById("sv-original").textContent = (m.original_kb / 1024).toFixed(2) + " MB" + resLabel;
        if (m.original_kb < 1024) {
            document.getElementById("sv-original").textContent = m.original_kb.toFixed(1) + " KB" + resLabel;
        }
        document.getElementById("sv-neural").textContent   = m.bottleneck_kb.toFixed(1) + " KB";
        document.getElementById("sv-jpeg").textContent     = j.size_kb.toFixed(1) + " KB";
        document.getElementById("sv-jpeg-q").textContent   = j.quality;

        // Images
        setImage("img-original",    data.original);
        setImage("img-neural",      data.neural);
        setImage("img-jpeg",        data.jpeg);
        setImage("slider-img-left", data.original);
        setImage("slider-img-right",data.neural);

        // Badges
        document.getElementById("badge-neural-psnr").textContent = m.psnr + " dB";
        document.getElementById("badge-jpeg-psnr").textContent   = j.psnr + " dB";

        // Comparison table
        document.getElementById("tbl-n-psnr").textContent = m.psnr + " dB";
        document.getElementById("tbl-n-ssim").textContent = m.ssim;
        document.getElementById("tbl-j-psnr").textContent = j.psnr + " dB";
        document.getElementById("tbl-j-ssim").textContent = j.ssim;

        const wPsnr = document.getElementById("tbl-w-psnr");
        const wSsim = document.getElementById("tbl-w-ssim");
        if (m.psnr >= j.psnr) { wPsnr.textContent = "✦ Neural"; wPsnr.className = "winner-neural"; }
        else                  { wPsnr.textContent = "JPEG";      wPsnr.className = "winner-jpeg";   }
        if (m.ssim >= j.ssim) { wSsim.textContent = "✦ Neural"; wSsim.className = "winner-neural"; }
        else                  { wSsim.textContent = "JPEG";      wSsim.className = "winner-jpeg";   }

        // Animate cards
        document.querySelectorAll(".metric-card").forEach(c => {
            c.classList.remove("animate-in");
            void c.offsetWidth;
            c.classList.add("animate-in");
        });
    }

    function setValue(id, val) { document.getElementById(id).textContent = val; }
    function setBar(id, pct)  { document.getElementById(id).style.width = pct + "%"; }
    function setImage(id, b64){ document.getElementById(id).src = "data:image/png;base64," + b64; }

    // ─────────── Tabs ───────────
    document.querySelectorAll(".tab").forEach(t => {
        t.addEventListener("click", () => {
            document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
            t.classList.add("active");
            const v = t.dataset.tab;
            document.getElementById("view-side-by-side").style.display = v === "side-by-side" ? "" : "none";
            document.getElementById("view-slider").style.display       = v === "slider" ? "" : "none";
        });
    });

    // ─────────── Comparison Slider ───────────
    const sliderContainer = document.getElementById("slider-container");
    const sliderOverlay   = document.getElementById("slider-overlay");
    const sliderHandle    = document.getElementById("slider-handle");
    let isDragging = false;

    function moveSlider(x) {
        const rect = sliderContainer.getBoundingClientRect();
        let pct = ((x - rect.left) / rect.width) * 100;
        pct = Math.max(0, Math.min(100, pct));
        sliderOverlay.style.width = pct + "%";
        sliderHandle.style.left   = pct + "%";
    }

    sliderContainer.addEventListener("mousedown", e => { isDragging = true; moveSlider(e.clientX); });
    window.addEventListener("mousemove", e => { if (isDragging) moveSlider(e.clientX); });
    window.addEventListener("mouseup", () => isDragging = false);

    sliderContainer.addEventListener("touchstart", e => { isDragging = true; moveSlider(e.touches[0].clientX); }, { passive: true });
    window.addEventListener("touchmove", e => { if (isDragging) moveSlider(e.touches[0].clientX); }, { passive: true });
    window.addEventListener("touchend", () => isDragging = false);
});
