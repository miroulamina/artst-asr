const audioFileInput = document.getElementById("audioFile");
const modeSelect = document.getElementById("mode");
const transcribeBtn = document.getElementById("transcribeBtn");
const recordBtn = document.getElementById("recordBtn");
const statusText = document.getElementById("status");
const audioPlayer = document.getElementById("player");
const warningBox = document.getElementById("warning");
const resultBox = document.getElementById("result");
const metaText = document.getElementById("meta");
const beamsList = document.getElementById("beams");

let mediaRecorder = null;
let recordedChunks = [];

function showAudioPreview(blob) {
  audioPlayer.src = URL.createObjectURL(blob);
  audioPlayer.style.display = "block";
}

function showResult(data) {
  if (data.warning) {
    warningBox.textContent = "Warning: " + data.warning;
    warningBox.style.display = "block";
  } else {
    warningBox.style.display = "none";
  }

  resultBox.textContent = data.transcription || "(empty)";

  const conf =
    data.confidence != null
      ? `Confidence: ${(data.confidence * 100).toFixed(1)}%`
      : "Confidence: N/A";
  metaText.textContent =
    `Mode: ${data.decoding_mode} | ${conf} | ` +
    `Audio: ${data.duration_sec}s (peak=${data.peak_level}) | Latency: ${data.latency_sec}s`;

  beamsList.innerHTML = "";
  (data.hypotheses || []).forEach((hyp, index) => {
    const li = document.createElement("li");
    const scoreText =
      hyp.confidence != null ? ` (${(hyp.confidence * 100).toFixed(1)}%)` : "";
    li.textContent = `#${index + 1}: ${hyp.text}${scoreText}`;
    beamsList.appendChild(li);
  });
}

async function sendAudioToAPI(blob, filename) {
  showAudioPreview(blob);
  statusText.textContent = "Transcribing...";
  transcribeBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", blob, filename);
  formData.append("mode", modeSelect.value);
  formData.append("num_beams", modeSelect.value === "beam" ? "5" : "1");

  try {
    const response = await fetch("/transcribe", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Transcription failed");
    }
    showResult(data);
    statusText.textContent = "Done";
  } catch (error) {
    statusText.textContent = "Error: " + error.message;
  } finally {
    transcribeBtn.disabled = false;
  }
}

transcribeBtn.addEventListener("click", () => {
  const file = audioFileInput.files[0];
  if (!file) {
    alert("Please select an audio file first.");
    return;
  }
  sendAudioToAPI(file, file.name);
});

recordBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    recordBtn.textContent = "Start Mic Recording";
    recordBtn.classList.remove("recording");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordedChunks.push(event.data);
    };

    mediaRecorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      const audioBlob = new Blob(recordedChunks, { type: "audio/webm" });
      sendAudioToAPI(audioBlob, "recording.webm");
    };

    mediaRecorder.start();
    recordBtn.textContent = "Stop & Transcribe";
    recordBtn.classList.add("recording");
    statusText.textContent = "Recording...";
  } catch (error) {
    statusText.textContent = "Mic error: " + error.message;
  }
});
