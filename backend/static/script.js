
// ======================================================
// PIPERGUARD - LEAF ANALYSIS, CROPPING & CAMERA
// ======================================================
"use strict";

const galleryInput = document.getElementById("galleryInput");
const cameraInput = document.getElementById("cameraInput");

// Supports either the existing app IDs or the new analysis page IDs.
const imageInput =
    document.getElementById("imageInput") || galleryInput;

const previewContainer =
    document.getElementById("previewContainer") ||
    document.getElementById("imageStage");

const previewImage =
    document.getElementById("previewImage") ||
    document.getElementById("sourceImage");

const analyzeButton = document.getElementById("analyzeButton");
const loading = document.getElementById("loading");
const result =
    document.getElementById("result") ||
    document.getElementById("resultCard");

const cropButton = document.getElementById("cropButton");
const resetButton = document.getElementById("resetButton");
const cropPreview = document.getElementById("cropPreview");
const croppedPreview = document.getElementById("croppedPreview");
const changeButton = document.getElementById("changeButton");

const cameraButton = document.getElementById("cameraButton");
const cameraPanel = document.getElementById("cameraPanel");
const cameraVideo = document.getElementById("cameraVideo");
const captureButton = document.getElementById("captureButton");
const closeCameraButton = document.getElementById("closeCameraButton");
const message = document.getElementById("message");

let selectedFile = null;
let croppedBlob = null;
let cropper = null;
let cameraStream = null;
let isAnalyzing = false;
let previewObjectUrl = null;
let cropObjectUrl = null;

// ------------------------------------------------------
// MESSAGES
// ------------------------------------------------------

function showMessage(text, isError = false) {
    if (message) {
        message.textContent = text;
        message.classList.toggle("error", isError);
        message.style.display = "block";
    } else {
        alert(text);
    }
}

function clearMessage() {
    if (!message) return;

    message.textContent = "";
    message.style.display = "none";
    message.classList.remove("error");
}

function destroyCropper() {
    if (cropper) {
        cropper.destroy();
        cropper = null;
    }
}

function releaseObjectUrls() {
    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
        previewObjectUrl = null;
    }

    if (cropObjectUrl) {
        URL.revokeObjectURL(cropObjectUrl);
        cropObjectUrl = null;
    }
}

// ------------------------------------------------------
// IMAGE SELECTION
// ------------------------------------------------------

function showPreview(file) {
    clearMessage();

    if (!file || !file.type.startsWith("image/")) {
        showMessage("Please select a valid image file.", true);
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        showMessage("Please select an image smaller than 15 MB.", true);
        return;
    }

    if (!previewImage || !previewContainer) {
        showMessage("Image preview elements are missing from the HTML.", true);
        return;
    }

    if (!window.Cropper) {
        showMessage(
            "The cropping library did not load. Check your internet connection.",
            true
        );
        return;
    }

    selectedFile = file;
    croppedBlob = null;

    destroyCropper();

    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
    }

    if (cropObjectUrl) {
        URL.revokeObjectURL(cropObjectUrl);
        cropObjectUrl = null;
    }

    previewObjectUrl = URL.createObjectURL(file);

    if (cropPreview) cropPreview.style.display = "none";
    if (result) result.style.display = "none";

    previewImage.onload = function () {
        previewContainer.style.display = "block";
        previewContainer.hidden = false;

        if (cropButton) cropButton.hidden = false;
        if (resetButton) resetButton.hidden = false;

        cropper = new Cropper(previewImage, {
            viewMode: 1,
            dragMode: "crop",
            autoCrop: false,
            responsive: true,
            background: false,
            movable: true,
            zoomable: true,
            rotatable: false,
            scalable: false,
            guides: true,
            center: true,
            highlight: true,
            cropBoxMovable: true,
            cropBoxResizable: true,
            toggleDragModeOnDblclick: false
        });
    };

    previewImage.onerror = function () {
        showMessage("Could not load this image. Please try another.", true);
    };

    previewImage.src = previewObjectUrl;

    if (analyzeButton) analyzeButton.disabled = true;

    console.log("PiperGuard image selected:", file.name);
}

imageInput?.addEventListener("change", function () {
    if (this.files?.[0]) showPreview(this.files[0]);
});

cameraInput?.addEventListener("change", function () {
    if (this.files?.[0]) showPreview(this.files[0]);
});

// ------------------------------------------------------
// CROP IMAGE
// ------------------------------------------------------

cropButton?.addEventListener("click", function () {
    clearMessage();

    if (!cropper) {
        showMessage("Please choose an image first.", true);
        return;
    }

    const selection = cropper.getData(true);

    if (
        !selection.width ||
        !selection.height ||
        selection.width < 20 ||
        selection.height < 20
    ) {
        showMessage("Draw a box around one leaf before cropping.", true);
        return;
    }

    const canvas = cropper.getCroppedCanvas({
        maxWidth: 1600,
        maxHeight: 1600,
        fillColor: "#ffffff",
        imageSmoothingEnabled: true,
        imageSmoothingQuality: "high"
    });

    if (!canvas) {
        showMessage("Could not crop this image.", true);
        return;
    }

    canvas.toBlob(function (blob) {
        if (!blob) {
            showMessage("Could not create the cropped image.", true);
            return;
        }

        croppedBlob = blob;

        if (cropObjectUrl) {
            URL.revokeObjectURL(cropObjectUrl);
        }

        cropObjectUrl = URL.createObjectURL(blob);

        if (croppedPreview) {
            croppedPreview.src = cropObjectUrl;
        }

        if (cropPreview) {
            cropPreview.style.display = "block";
            cropPreview.hidden = false;
        }

        if (cropButton) cropButton.hidden = true;
        if (analyzeButton) analyzeButton.disabled = false;

        cropPreview?.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });
    }, "image/jpeg", 0.95);
});

function resetCropSelection() {
    clearMessage();
    croppedBlob = null;

    if (cropPreview) cropPreview.style.display = "none";

    if (cropObjectUrl) {
        URL.revokeObjectURL(cropObjectUrl);
        cropObjectUrl = null;
    }

    if (croppedPreview) croppedPreview.removeAttribute("src");

    destroyCropper();

    if (selectedFile && previewImage) {
        cropper = new Cropper(previewImage, {
            viewMode: 1,
            dragMode: "crop",
            autoCrop: false,
            responsive: true,
            background: false,
            movable: true,
            zoomable: true,
            guides: true,
            cropBoxMovable: true,
            cropBoxResizable: true,
            toggleDragModeOnDblclick: false
        });
    }

    if (cropButton) cropButton.hidden = false;
    if (analyzeButton) analyzeButton.disabled = true;
}

resetButton?.addEventListener("click", resetCropSelection);
changeButton?.addEventListener("click", resetCropSelection);

// ------------------------------------------------------
// CAMERA CAPTURE
// ------------------------------------------------------

async function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    if (cameraVideo) cameraVideo.srcObject = null;
    if (cameraPanel) cameraPanel.hidden = true;
}

cameraButton?.addEventListener("click", async function () {
    clearMessage();

    if (!navigator.mediaDevices?.getUserMedia) {
        showMessage(
            "Camera access is unavailable. Use localhost or HTTPS and check browser permissions.",
            true
        );
        return;
    }

    try {
        await stopCamera();

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: "environment" } },
            audio: false
        });

        cameraVideo.srcObject = cameraStream;
        cameraPanel.hidden = false;
        await cameraVideo.play();
    } catch (error) {
        await stopCamera();
        showMessage(
            "Could not open the camera. Allow camera permission in your browser.",
            true
        );
    }
});

captureButton?.addEventListener("click", function () {
    if (!cameraVideo?.videoWidth || !cameraVideo?.videoHeight) {
        showMessage("The camera is not ready yet.", true);
        return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = cameraVideo.videoWidth;
    canvas.height = cameraVideo.videoHeight;

    canvas.getContext("2d").drawImage(
        cameraVideo,
        0,
        0,
        canvas.width,
        canvas.height
    );

    canvas.toBlob(async function (blob) {
        if (!blob) {
            showMessage("Could not capture the image.", true);
            return;
        }

        const photo = new File(
            [blob],
            "piper_guard_camera.jpg",
            { type: "image/jpeg" }
        );

        await stopCamera();
        showPreview(photo);
    }, "image/jpeg", 0.95);
});

closeCameraButton?.addEventListener("click", stopCamera);

// ------------------------------------------------------
// DISPLAY RECOMMENDATIONS
// ------------------------------------------------------

function displayRecommendation(value) {
    const output = document.getElementById("recommendation");
    if (!output) return;

    output.replaceChildren();

    if (!value) {
        output.textContent = "No guidance available.";
        return;
    }

    if (typeof value === "string") {
        output.textContent = value;
        return;
    }

    if (Array.isArray(value)) {
        const list = document.createElement("ul");

        value.forEach(item => {
            const li = document.createElement("li");
            li.textContent = typeof item === "string"
                ? item
                : JSON.stringify(item);
            list.appendChild(li);
        });

        output.appendChild(list);
        return;
    }

    output.textContent = Object.entries(value)
        .map(([key, item]) => {
            const label = key.replaceAll("_", " ");
            return label + ": " +
                (typeof item === "string" ? item : JSON.stringify(item));
        })
        .join("\n\n");
}

// ------------------------------------------------------
// ANALYZE SELECTED/CROPPED IMAGE
// ------------------------------------------------------

analyzeButton?.addEventListener("click", async function () {
    if (isAnalyzing) return;

    if (!croppedBlob) {
        showMessage("Select a leaf and click Crop Selected Leaf first.", true);
        return;
    }

    isAnalyzing = true;
    analyzeButton.disabled = true;

    if (loading) {
        loading.style.display = "block";
        loading.hidden = false;
    }

    if (result) result.style.display = "none";

    const originalText = analyzeButton.textContent;
    analyzeButton.textContent = "Analyzing...";

    const formData = new FormData();
    formData.append("image", croppedBlob, "piper_guard_selected_leaf.jpg");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error("The server returned an invalid response.");
        }

        if (!response.ok || data.success === false || data.error) {
            throw new Error(
                data.error || "The server could not analyze this image."
            );
        }

        const predictionElement =
            document.getElementById("prediction") ||
            document.getElementById("predictionName");

        const statusElement =
            document.getElementById("status") ||
            document.getElementById("predictionStatus");

        if (predictionElement) {
            predictionElement.textContent =
                data.prediction ||
                data.detected_class ||
                data.predicted_class ||
                "Result unavailable";
        }

        if (statusElement) {
            statusElement.textContent = data.status || "";
        }

        const confidence = document.getElementById("confidence");
        const confidenceDisplay =
            document.getElementById("predictionConfidence");

        if (confidence) {
            confidence.textContent =
                data.confidence != null
                    ? String(data.confidence)
                    : "";
        }

        if (confidenceDisplay) {
            const value = Number(data.confidence);
            confidenceDisplay.textContent = Number.isFinite(value)
                ? "Confidence: " +
                  (value <= 1
                      ? (value * 100).toFixed(2)
                      : value.toFixed(2)) + "%"
                : "";
        }

        const recommendationSection =
            document.getElementById("recommendationSection");

        if (data.recommendation && recommendationSection) {
            const title = document.getElementById("recommendationTitle");
            const fertilizer = document.getElementById("fertilizerText");
            const manure = document.getElementById("manureText");

            if (title) {
                title.textContent =
                    data.recommendation.title || "Recommendations";
            }

            if (fertilizer) {
                fertilizer.textContent =
                    data.recommendation.fertilizer ||
                    "No recommendation available.";
            }

            if (manure) {
                manure.textContent =
                    data.recommendation.organic_option ||
                    "No recommendation available.";
            }

            recommendationSection.style.display = "block";
        } else {
            displayRecommendation(
                data.recommendation ?? data.guidance
            );

            if (recommendationSection) {
                recommendationSection.style.display = "none";
            }
        }

        if (result) result.style.display = "block";

        await loadPredictionHistory();

    } catch (error) {
        console.error("PiperGuard prediction error:", error);
        showMessage(
            error.message || "Could not analyze the selected leaf.",
            true
        );
    } finally {
        isAnalyzing = false;
        if (loading) {
            loading.style.display = "none";
            loading.hidden = true;
        }
        analyzeButton.disabled = false;
        analyzeButton.textContent = originalText;
    }
});

// ------------------------------------------------------
// NUTRIENT GUIDE
// ------------------------------------------------------

const nutrientInformation = {
    nitrogen: {
        title: "Nitrogen Deficiency",
        role: "Nitrogen supports growth and chlorophyll formation.",
        symptoms: "General yellowing of older leaves and reduced growth can occur.",
        management: "Consider nitrogen fertilizer only after confirming deficiency and checking local agricultural recommendations."
    },
    potassium: {
        title: "Potassium Deficiency",
        role: "Potassium supports water regulation and normal plant function.",
        symptoms: "Yellowing or browning along leaf margins can occur.",
        management: "Consider potassium fertilizer only after confirming deficiency and checking local agricultural recommendations."
    },
    magnesium: {
        title: "Magnesium Deficiency",
        role: "Magnesium is essential for chlorophyll and photosynthesis.",
        symptoms: "Yellowing between veins, sometimes more noticeable on older leaves, can occur.",
        management: "Magnesium sulphate may be considered after confirmation. Check soil conditions and local agricultural guidance."
    },
    iron: {
        title: "Iron Deficiency",
        role: "Iron supports chlorophyll formation and plant processes.",
        symptoms: "Young leaves may yellow between veins while veins remain greener.",
        management: "Consider an appropriate iron product only after confirmation and local agricultural advice."
    }
};

const nutrientDetails = document.getElementById("nutrientDetails");
const closeNutrientDetails =
    document.getElementById("closeNutrientDetails");

document.querySelectorAll("[data-nutrient]").forEach(card => {
    card.addEventListener("click", function () {
        const nutrient = nutrientInformation[this.dataset.nutrient];
        if (!nutrient || !nutrientDetails) return;

        const fields = {
            nutrientDetailTitle: nutrient.title,
            nutrientRole: nutrient.role,
            nutrientSymptoms: nutrient.symptoms,
            nutrientManagement: nutrient.management
        };

        Object.entries(fields).forEach(([id, text]) => {
            const element = document.getElementById(id);
            if (element) element.textContent = text;
        });

        nutrientDetails.hidden = false;
        nutrientDetails.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    });
});

closeNutrientDetails?.addEventListener("click", function () {
    if (nutrientDetails) nutrientDetails.hidden = true;
});

// ------------------------------------------------------
// PREDICTION HISTORY
// ------------------------------------------------------

async function loadPredictionHistory() {
    const historyList = document.getElementById("historyList");
    const historyMessage = document.getElementById("historyMessage");

    if (!historyList || !historyMessage) return;

    historyMessage.textContent = "Loading prediction history...";
    historyList.replaceChildren();

    try {
        const response = await fetch("/history");
        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Unable to load history.");
        }

        if (!Array.isArray(data.history) || !data.history.length) {
            historyMessage.textContent = "No predictions saved yet.";
            return;
        }

        historyMessage.textContent =
            `${data.history.length} recent prediction(s)`;

        data.history.forEach(item => {
            const card = document.createElement("article");
            card.className = "history-card";

            const title = document.createElement("h3");
            title.textContent = item.predicted_class || "Prediction";

            const date = document.createElement("p");
            date.textContent = "Date: " +
                (item.created_at || "Not available");

            const filename = document.createElement("p");
            filename.textContent = "Image filename: " +
                (item.image_filename || "Not available");

            card.append(title, date, filename);
            historyList.appendChild(card);
        });
    } catch (error) {
        historyMessage.textContent = "Could not load prediction history.";
        console.error("History loading error:", error);
    }
}

document.getElementById("refreshHistoryButton")
    ?.addEventListener("click", loadPredictionHistory);

document.getElementById("clearHistoryButton")
    ?.addEventListener("click", async function () {
        if (!window.confirm("Clear all saved prediction history?")) return;

        try {
            const response = await fetch("/history/clear", {
                method: "POST"
            });
            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.error || "Unable to clear history.");
            }

            await loadPredictionHistory();
        } catch (error) {
            console.error("Clear history error:", error);
            alert("Could not clear history. Please try again.");
        }
    });

loadPredictionHistory();

// ------------------------------------------------------
// CLEANUP
// ------------------------------------------------------

window.addEventListener("pagehide", function () {
    stopCamera();
    destroyCropper();
    releaseObjectUrls();
});

console.log("PiperGuard leaf analysis script loaded.");
