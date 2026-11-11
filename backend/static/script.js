
"use strict";

// ============================================================
// PIPERGUARD — COMPLETE FRONTEND SCRIPT
// Leaf upload, cropping, camera, prediction, history and chatbot
// ============================================================

(() => {
    // --------------------------------------------------------
    // 1. DOM ELEMENTS
    // --------------------------------------------------------

    const galleryInput = document.getElementById("galleryInput");
    const cameraInput = document.getElementById("cameraInput");

    const previewContainer = document.getElementById("previewContainer");
    const previewImage = document.getElementById("previewImage");
    const analyzeButton = document.getElementById("analyzeButton");
    const loading = document.getElementById("loading");
    const result = document.getElementById("result");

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

    const messageElement = document.getElementById("message");

    // Existing chatbot HTML IDs from index.html
    const chatToggle = document.getElementById("chatToggle");
    const chatWidget = document.getElementById("chatWidget");
    const chatClose = document.getElementById("chatClose");
    const chatForm = document.getElementById("chatForm");
    const chatInput = document.getElementById("chatInput");
    const chatMessages = document.getElementById("chatMessages");

    let selectedFile = null;
    let croppedBlob = null;
    let cropper = null;
    let cameraStream = null;
    let isAnalyzing = false;
    let isChatSending = false;
    let previewObjectUrl = null;
    let cropObjectUrl = null;

    // Used by the chatbot to explain the latest prediction.
    let latestDetectedClass = null;

    // --------------------------------------------------------
    // 2. MESSAGE AND CLEANUP HELPERS
    // --------------------------------------------------------

    function showMessage(text, isError = false) {
        if (!messageElement) {
            console[isError ? "error" : "log"](text);
            return;
        }

        messageElement.textContent = text;
        messageElement.classList.toggle("error", isError);
        messageElement.style.display = "block";
        messageElement.hidden = false;
    }

    function clearMessage() {
        if (!messageElement) return;

        messageElement.textContent = "";
        messageElement.classList.remove("error");
        messageElement.style.display = "none";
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

    function hideResult() {
        if (result) {
            result.style.display = "none";
        }

        const recommendationSection =
            document.getElementById("recommendationSection");

        if (recommendationSection) {
            recommendationSection.style.display = "none";
        }
    }

    // --------------------------------------------------------
    // 3. IMAGE PREVIEW AND SELECTION
    // --------------------------------------------------------

    function showPreview(file) {
        clearMessage();

        if (!file || !file.type.startsWith("image/")) {
            showMessage("Please select a valid image file.", true);
            return;
        }

        if (file.size > 15 * 1024 * 1024) {
            showMessage(
                "Please select an image smaller than 15 MB.",
                true
            );
            return;
        }

        if (!previewImage || !previewContainer) {
            showMessage(
                "Image preview elements are missing from index.html.",
                true
            );
            return;
        }

        if (!window.Cropper) {
            showMessage(
                "The cropping library did not load. Check your Cropper.js script and internet connection.",
                true
            );
            return;
        }

        selectedFile = file;
        croppedBlob = null;
        latestDetectedClass = null;

        destroyCropper();

        if (previewObjectUrl) {
            URL.revokeObjectURL(previewObjectUrl);
        }

        if (cropObjectUrl) {
            URL.revokeObjectURL(cropObjectUrl);
            cropObjectUrl = null;
        }

        previewObjectUrl = URL.createObjectURL(file);

        if (cropPreview) {
            cropPreview.style.display = "none";
            cropPreview.hidden = true;
        }

        if (croppedPreview) {
            croppedPreview.removeAttribute("src");
        }

        hideResult();

        if (analyzeButton) {
            analyzeButton.disabled = true;
        }

        previewImage.onload = function () {
            previewContainer.style.display = "block";
            previewContainer.hidden = false;

            if (cropButton) {
                cropButton.hidden = false;
                cropButton.style.display = "";
            }

            if (resetButton) {
                resetButton.hidden = false;
            }

            if (changeButton) {
                changeButton.hidden = false;
            }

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

            showMessage(
                "Draw a box around one black pepper leaf, then click Crop Selected Leaf."
            );
        };

        previewImage.onerror = function () {
            showMessage(
                "Could not load this image. Please try another.",
                true
            );
        };

        previewImage.src = previewObjectUrl;

        console.log("PiperGuard image selected:", file.name);
    }

    galleryInput?.addEventListener("change", function () {
        if (this.files && this.files[0]) {
            showPreview(this.files[0]);
        }

        // Permit choosing the same file again.
        this.value = "";
    });

    cameraInput?.addEventListener("change", function () {
        if (this.files && this.files[0]) {
            showPreview(this.files[0]);
        }

        this.value = "";
    });

    // --------------------------------------------------------
    // 4. CROP THE SELECTED LEAF
    // --------------------------------------------------------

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
            showMessage(
                "Draw a box around one leaf before cropping.",
                true
            );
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
                showMessage(
                    "Could not create the cropped image.",
                    true
                );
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

            if (cropButton) {
                cropButton.hidden = true;
            }

            if (analyzeButton) {
                analyzeButton.disabled = false;
            }

            showMessage(
                "Leaf cropped successfully. Click Analyze Leaf to continue."
            );

            cropPreview?.scrollIntoView({
                behavior: "smooth",
                block: "nearest"
            });
        }, "image/jpeg", 0.95);
    });

    function resetCropSelection() {
        clearMessage();
        croppedBlob = null;
        latestDetectedClass = null;

        if (cropPreview) {
            cropPreview.style.display = "none";
            cropPreview.hidden = true;
        }

        if (cropObjectUrl) {
            URL.revokeObjectURL(cropObjectUrl);
            cropObjectUrl = null;
        }

        if (croppedPreview) {
            croppedPreview.removeAttribute("src");
        }

        destroyCropper();

        if (selectedFile && previewImage && window.Cropper) {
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

        if (cropButton) {
            cropButton.hidden = false;
        }

        if (analyzeButton) {
            analyzeButton.disabled = true;
        }

        hideResult();
    }

    resetButton?.addEventListener("click", resetCropSelection);
    changeButton?.addEventListener("click", resetCropSelection);

    // --------------------------------------------------------
    // 5. CAMERA
    // --------------------------------------------------------

    async function stopCamera() {
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }

        if (cameraVideo) {
            cameraVideo.srcObject = null;
        }

        if (cameraPanel) {
            cameraPanel.hidden = true;
        }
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
                video: {
                    facingMode: { ideal: "environment" }
                },
                audio: false
            });

            if (!cameraVideo || !cameraPanel) {
                await stopCamera();
                showMessage(
                    "Camera elements are missing from index.html.",
                    true
                );
                return;
            }

            cameraVideo.srcObject = cameraStream;
            cameraPanel.hidden = false;
            await cameraVideo.play();

        } catch (error) {
            console.error("Camera error:", error);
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

        const context = canvas.getContext("2d");

        if (!context) {
            showMessage("Could not capture the image.", true);
            return;
        }

        context.drawImage(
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

    // --------------------------------------------------------
    // 6. RECOMMENDATION DISPLAY HELPER
    // --------------------------------------------------------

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
                const label = key.replace(/_/g, " ");

                return label + ": " +
                    (
                        typeof item === "string"
                            ? item
                            : JSON.stringify(item)
                    );
            })
            .join("\n\n");
    }

    // --------------------------------------------------------
    // 7. SHARE PREDICTION WITH CHATBOT
    // --------------------------------------------------------

    // Expose this function globally so the prediction handler
    // and chatbot can use the same latest detected class.
    window.setPiperGuardChatPrediction = function (className) {
        latestDetectedClass =
            typeof className === "string" ? className : null;
    };

    // --------------------------------------------------------
    // 8. ANALYZE IMAGE USING FLASK
    // --------------------------------------------------------

    analyzeButton?.addEventListener("click", async function () {
        if (isAnalyzing) return;

        if (!croppedBlob) {
            showMessage(
                "Select a leaf and click Crop Selected Leaf first.",
                true
            );
            return;
        }

        isAnalyzing = true;
        analyzeButton.disabled = true;

        if (loading) {
            loading.style.display = "block";
            loading.hidden = false;
        }

        if (result) {
            result.style.display = "none";
        }

        const originalText = analyzeButton.textContent;
        analyzeButton.textContent = "Analyzing...";

        clearMessage();

        const formData = new FormData();

        formData.append(
            "image",
            croppedBlob,
            "piper_guard_selected_leaf.jpg"
        );

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });

            let data;

            try {
                data = await response.json();
            } catch {
                throw new Error(
                    "The server returned an invalid response."
                );
            }

            if (!response.ok || !data.success || data.error) {
                if (data.code === "LEAF_NOT_DETECTED") {
                    throw new Error(
                        data.error ||
                        "No leaf was detected. Please choose a clearer image."
                    );
                }

                throw new Error(
                    data.error ||
                    "The server could not analyze this image."
                );
            }

            // Store the actual prediction, not the history response.
            window.setPiperGuardChatPrediction(data.detected_class);

            const predictionElement =
                document.getElementById("prediction");

            const statusElement =
                document.getElementById("status");

            if (predictionElement) {
                predictionElement.textContent =
                    data.prediction ||
                    data.detected_class ||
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

                confidenceDisplay.textContent =
                    Number.isFinite(value)
                        ? `Confidence: ${value.toFixed(2)}%`
                        : "";
            }

            const recommendationSection =
                document.getElementById("recommendationSection");

            if (data.recommendation && recommendationSection) {
                const title =
                    document.getElementById("recommendationTitle");

                const fertilizer =
                    document.getElementById("fertilizerText");

                const manure =
                    document.getElementById("manureText");

                const advice =
                    document.getElementById("adviceText");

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

                if (advice) {
                    advice.textContent =
                        data.recommendation.advice || "";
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

            if (result) {
                result.style.display = "block";
                result.hidden = false;
                result.scrollIntoView({
                    behavior: "smooth",
                    block: "nearest"
                });
            }

            showMessage(
                "Analysis completed. You can ask PiperGuard Assistant to explain your result."
            );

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

            analyzeButton.disabled = !croppedBlob;
            analyzeButton.textContent = originalText;
        }
    });

    // --------------------------------------------------------
    // 9. INTERACTIVE NUTRIENT GUIDE
    // --------------------------------------------------------

    const nutrientInformation = {
        nitrogen: {
            title: "Nitrogen Deficiency",
            role: "Nitrogen supports plant growth and chlorophyll formation.",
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

    const nutrientDetails =
        document.getElementById("nutrientDetails");

    const closeNutrientDetails =
        document.getElementById("closeNutrientDetails");

    document.querySelectorAll("[data-nutrient]").forEach(card => {
        card.addEventListener("click", function () {
            const nutrient =
                nutrientInformation[this.dataset.nutrient];

            if (!nutrient || !nutrientDetails) return;

            const fields = {
                nutrientDetailTitle: nutrient.title,
                nutrientRole: nutrient.role,
                nutrientSymptoms: nutrient.symptoms,
                nutrientManagement: nutrient.management
            };

            Object.entries(fields).forEach(([id, text]) => {
                const element = document.getElementById(id);

                if (element) {
                    element.textContent = text;
                }
            });

            nutrientDetails.hidden = false;

            nutrientDetails.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        });
    });

    closeNutrientDetails?.addEventListener("click", function () {
        if (nutrientDetails) {
            nutrientDetails.hidden = true;
        }
    });

    // --------------------------------------------------------
    // 10. PREDICTION HISTORY
    // --------------------------------------------------------

    async function loadPredictionHistory() {
        const historyList =
            document.getElementById("historyList");

        const historyMessage =
            document.getElementById("historyMessage");

        if (!historyList || !historyMessage) return;

        historyMessage.textContent =
            "Loading prediction history...";

        historyList.replaceChildren();

        try {
            const response = await fetch("/api/history", {
                method: "GET"
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(
                    data.error || "Unable to load history."
                );
            }

            if (!Array.isArray(data.history) ||
                data.history.length === 0) {
                historyMessage.textContent =
                    "No predictions saved yet.";
                return;
            }

            historyMessage.textContent =
                `${data.history.length} recent prediction(s)`;

            data.history.forEach(item => {
                const card = document.createElement("article");
                card.className = "history-card";

                const title = document.createElement("h3");
                title.textContent =
                    item.predicted_class || "Prediction";

                const date = document.createElement("p");
                date.textContent =
                    "Date: " + (item.created_at || "Not available");

                const filename = document.createElement("p");
                filename.textContent =
                    "Image filename: " +
                    (item.image_filename || "Not available");

                const confidence = document.createElement("p");

                confidence.textContent =
                    item.confidence != null
                        ? `Confidence: ${item.confidence}%`
                        : "";

                card.append(title, date, filename, confidence);
                historyList.appendChild(card);
            });

        } catch (error) {
            historyMessage.textContent =
                "Could not load prediction history.";

            console.error("History loading error:", error);
        }
    }

    document.getElementById("refreshHistoryButton")
        ?.addEventListener("click", loadPredictionHistory);

    document.getElementById("clearHistoryButton")
        ?.addEventListener("click", async function () {
            if (!window.confirm(
                "Clear all saved prediction history?"
            )) {
                return;
            }

            try {
                const response = await fetch(
                    "/api/history/clear",
                    { method: "POST" }
                );

                const data = await response.json();

                if (!response.ok || !data.success) {
                    throw new Error(
                        data.error || "Unable to clear history."
                    );
                }

                await loadPredictionHistory();

            } catch (error) {
                console.error("Clear history error:", error);

                alert(
                    "Could not clear history. Please try again."
                );
            }
        });

    // --------------------------------------------------------
    // 11. PIPERGUARD SMART FARMING CHATBOT
    // --------------------------------------------------------

    function openChat() {
        if (!chatWidget) return;

        chatWidget.hidden = false;
        chatToggle?.setAttribute("aria-expanded", "true");

        chatInput?.focus();
    }

    function closeChat() {
        if (!chatWidget) return;

        chatWidget.hidden = true;
        chatToggle?.setAttribute("aria-expanded", "false");

        chatToggle?.focus();
    }

    chatToggle?.addEventListener("click", function () {
        if (!chatWidget) return;

        if (chatWidget.hidden) {
            openChat();
        } else {
            closeChat();
        }
    });

    chatClose?.addEventListener("click", closeChat);

    function addChatMessage(text, sender) {
        if (!chatMessages) return null;

        const bubble = document.createElement("div");

        bubble.className = `chat-bubble ${sender}`;
        bubble.textContent = text;

        chatMessages.appendChild(bubble);
        chatMessages.scrollTop = chatMessages.scrollHeight;

        return bubble;
    }

    async function sendChatMessage(messageText) {
        const question = messageText.trim();

        if (!question || isChatSending || !chatMessages) return;

        if (question.length > 500) {
            addChatMessage(
                "Please keep your question under 500 characters.",
                "bot"
            );
            return;
        }

        isChatSending = true;
        openChat();

        addChatMessage(question, "user");

        if (chatInput) {
            chatInput.value = "";
            chatInput.disabled = true;
        }

        const sendButton =
            chatForm?.querySelector('button[type="submit"]');

        if (sendButton) {
            sendButton.disabled = true;
        }

        const loadingBubble =
            addChatMessage("Thinking...", "bot");

        try {
            const response = await fetch("/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    message: question,
                    detected_class: latestDetectedClass
                })
            });

            const data = await response.json();

            if (loadingBubble) {
                loadingBubble.textContent =
                    data.reply ||
                    data.error ||
                    "Sorry, I couldn't find an answer.";
            }

            if (!response.ok) {
                console.warn(
                    "Chatbot returned HTTP status:",
                    response.status
                );
            }

        } catch (error) {
            console.error("PiperGuard chatbot error:", error);

            if (loadingBubble) {
                loadingBubble.textContent =
                    "I couldn't connect to the assistant. Check that the Flask server is running.";
            }

        } finally {
            isChatSending = false;

            if (chatInput) {
                chatInput.disabled = false;
                chatInput.focus();
            }

            if (sendButton) {
                sendButton.disabled = false;
            }

            if (chatMessages) {
                chatMessages.scrollTop =
                    chatMessages.scrollHeight;
            }
        }
    }

    chatForm?.addEventListener("submit", function (event) {
        event.preventDefault();

        if (chatInput) {
            sendChatMessage(chatInput.value);
        }
    });

    document.querySelectorAll(
        ".chat-suggestions [data-question]"
    ).forEach(button => {
        button.addEventListener("click", function () {
            sendChatMessage(button.dataset.question);
        });
    });

    // --------------------------------------------------------
    // 12. INITIALIZATION AND CLEANUP
    // --------------------------------------------------------

    if (analyzeButton) {
        analyzeButton.disabled = true;
    }

    if (loading) {
        loading.style.display = "none";
        loading.hidden = true;
    }

    if (chatWidget) {
        chatWidget.hidden = true;
    }

    if (cropPreview) {
        cropPreview.hidden = true;
    }

    loadPredictionHistory();

    window.addEventListener("pagehide", function () {
        stopCamera();
        destroyCropper();
        releaseObjectUrls();
    });

    console.log(
        "PiperGuard frontend initialized: leaf analysis, history and chatbot."
    );
})();
