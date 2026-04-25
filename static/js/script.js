// Elements
const hamburger = document.getElementById("hamburger");
const manualPopup = document.getElementById("manualPopup");
const video = document.getElementById("webcam");
const predictedText = document.getElementById("predictedText");
const stopBtn = document.getElementById("stopCamera");
const startBtn = document.getElementById("startCamera");
const modal = document.getElementById("signModal");
const modalImg = document.getElementById("modalImage");
const modalTitle = document.getElementById("modalTitle");
const signLetter = document.getElementById("signLetter");

const sentenceText = document.getElementById("sentenceText");
const addLetterBtn = document.getElementById("addLetterBtn");
const addSpaceBtn = document.getElementById("addSpaceBtn");
const clearBtn = document.getElementById("clearBtn");

let mediaStream = null;
let predictionInterval = null;
let isPredicting = false;
let historyBuffer = [];

let currentSentence = "";
let currentStablePred = "";

// Toggle manual popup via hamburger
hamburger.onclick = () => {
  manualPopup.classList.toggle("hidden");
};

// Start camera
startBtn.onclick = async () => {
  if (isPredicting) return;
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = mediaStream;
    predictedText.innerText = "Initializing...";
    
    // Start predicting interval
    isPredicting = true;
    predictionInterval = setInterval(sendFrameToBackend, 500); // 2 FPS
  } catch (err) {
    alert("Camera access is required: " + err.message);
  }
};

// Stop camera
stopBtn.onclick = () => {
  if (mediaStream) {
    mediaStream.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    predictedText.innerText = "Camera stopped.";
  }
  if (predictionInterval) {
    clearInterval(predictionInterval);
    predictionInterval = null;
  }
  isPredicting = false;
};

// Function to capture frame and send
async function sendFrameToBackend() {
  if (!video.srcObject) return;

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("getContext");
  if (!ctx) {
      const ctx2d = canvas.getContext("2d");
      ctx2d.drawImage(video, 0, 0, canvas.width, canvas.height);
  } else {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  }

  // Get base64 representation
  const dataURL = canvas.toDataURL("image/jpeg", 0.7);

  try {
    const response = await fetch('/predict_frame', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ image: dataURL })
    });
    
    const result = await response.json();
    if (result.prediction && !result.error) {
       historyBuffer.push(result.prediction);
       if (historyBuffer.length > 5) historyBuffer.shift(); 
       
       // Smoothing
       const counts = {};
       let maxFreq = 0, mostFrequent = result.prediction;
       for (const p of historyBuffer) {
         counts[p] = (counts[p] || 0) + 1;
         if (counts[p] > maxFreq) {
             maxFreq = counts[p];
             mostFrequent = p;
         }
       }

       if (mostFrequent !== "?" && result.confidence > 0.4) {
           predictedText.innerText = mostFrequent + " (" + (result.confidence * 100).toFixed(1) + "%)";
           currentStablePred = mostFrequent;
       } else {
           predictedText.innerText = "Waiting for gesture...";
           currentStablePred = "";
       }
    }
  } catch (e) {
    console.error("Error sending frame:", e);
  }
}

function updateSentenceDisplay() {
   sentenceText.innerText = currentSentence || " ";
}

function addLetter() {
    if (currentStablePred) {
        currentSentence += currentStablePred;
        updateSentenceDisplay();
    }
}

function addSpace() {
    currentSentence += " ";
    updateSentenceDisplay();
}

function clearSentence() {
    currentSentence = "";
    updateSentenceDisplay();
}

addLetterBtn.onclick = addLetter;
addSpaceBtn.onclick = addSpace;
clearBtn.onclick = clearSentence;

document.addEventListener('keydown', (e) => {
    // Avoid double triggering if typing in some hypothetical input, though none exists here yet
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    if (e.key === ' ') {
        e.preventDefault();
        addSpace();
    } else if (e.key === 'a' || e.key === 'A') {
        addLetter();
    } else if (e.key === 'c' || e.key === 'C') {
        clearSentence();
    }
});

// Sign popup logic
function showSignPopup(letter) {
  // It's possible the image doesn't exist yet, but let's assume it points correctly
  modalImg.src = `/static/images/${letter}.jpg`;
  modalImg.onerror = () => { modalImg.src = ''; modalImg.alt = 'Image not found'; };
  modalTitle.innerText = `Sign: ${letter}`;
  signLetter.innerText = letter;
  modal.classList.remove("hidden");
}

function closeModal() {
  modal.classList.add("hidden");
}

// Make the modal logic global
window.showSignPopup = showSignPopup;
window.closeModal = closeModal;
