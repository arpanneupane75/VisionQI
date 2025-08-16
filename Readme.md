# 🎯 VisionQAI – Advanced Continuous Live Visual Question Answering System

&#x20;    &#x20;

---

## 📌 Project Overview

**VisionQAI** is a professional-grade Visual Question Answering (VQA) platform that combines **real-time computer vision, NLP, and speech interfaces**. It allows users to interact with live webcam feeds or uploaded images, providing answers to natural language questions with performance insights and confidence metrics. Ideal for **research, enterprise demos, and academic presentations**.

### Core Capabilities

- **Background webcam analysis** with seamless chat updates.
- **Batch image Q&A** for multiple questions simultaneously.
- **Voice input and TTS output** for an interactive experience.
- Real-time **confidence scoring** with customizable thresholds.
- **JSON session export** for analysis or research.
- Hardware-aware execution on **CPU, CUDA GPU, and Apple MPS**.



---

## 🖼️ System Showcase

### Image Upload Q&A
*Visual analysis of uploaded images with confidence scores and question answers.*

![Uploaded Image](screenshots/Image.jpg)
*Original uploaded image*

![Image Analysis Result](screenshots/image.png)
*Analysis result with confidence visualization*

![Detailed Image Result](screenshots/Image_result.png)
*Expanded view showing all question answers and confidence bars*

---

### Live Webcam Q&A
*Real-time analysis of live webcam feed with continuous Q&A updates.*

![Live Webcam Feed](screenshots/live.png)
*Live frame from webcam*

![Live Q&A Results](screenshots/live_results.png)
*Continuous Q&A chat with confidence scoring*
## ⚡ Key Features

### User Interaction

- **Intuitive Streamlit Interface:** Clean, responsive, and professional.
- **Continuous Live Webcam Q&A:** Real-time processing without intrusive video display.
- **Image Upload Q&A:** Batch question processing with detailed analysis.
- **Voice Input:** Speak questions directly to the system.
- **Text-to-Speech (TTS):** Confident answers read aloud for accessibility.

### Performance & Analytics

- **Inference Timing:** Per-frame or per-image performance metrics.
- **Confidence Visualization:** Color-coded bars (Green: High, Yellow: Medium, Red: Low).
- **Threshold Filtering:** Hide or grey out low-confidence answers.
- **Distribution Histogram:** Confidence score visualization for uploaded images.

### Advanced Configuration

- **Device Selection:** CPU, CUDA GPU, or Apple MPS.
- **Batch Size Control:** Customize question batch processing.
- **Persistent Session State:** Maintains chat history, preferences, and last answers.

### Export & Logging

- **JSON Export:** Full session download for auditing or research.
- **Error Handling:** Gracefully manages webcam, model, and audio errors.

---

## 🏗️ Technical Architecture

### Frontend (`app.py`)

- Streamlit interface managing text, voice, and file inputs.
- Dynamic results display with confidence metrics.
- Auto-refresh for continuous webcam processing.
- Confidence distribution histogram via `matplotlib`.

### Backend (`backend.py`)

- **Model:** `dandelin/vilt-b32-finetuned-vqa` from Hugging Face.
- **Framework:** PyTorch with hardware-aware allocation.
- Batch inference and confidence post-processing.

### Audio & Speech

- **Speech Recognition:** Google Web Speech API via `speech_recognition`.
- **Text-to-Speech:** Google TTS (`gTTS`) for audio playback.

### Computer Vision

- **OpenCV (**``**)** for webcam capture, preprocessing, and RGB conversion.

---

## 🗂️ Project Structure

```
vqa-live-system/
├── app.py                  # Streamlit frontend
├── backend.py              # VQA inference logic
├── requirements.txt        # Dependencies
├── screenshots/                   # Screenshots and assets
├── README.md               # Documentation
└── LICENSE                 # MIT License
```

---

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/arpanneupane75/VisionQI.git
cd vqa-live-system
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

> Refer to [PyTorch Installation Guide](https://pytorch.org/get-started/locally/) for correct versions.

---

## 🚀 Usage

```bash
streamlit run app.py
```

### Tabs Overview

- **Live Webcam Q&A:** Background webcam processing, text/voice questions, confidence metrics, TTS output.
- **Image Upload Q&A:** Upload images, process multiple questions, visualize confidence histogram, download JSON logs.
- **Settings & Info:** Configure device, confidence threshold, batch size, monitor model load status.

---

## 🔮 Future Enhancements

- Dynamic selection of VQA models.
- Fine-tuning interface for domain-specific datasets.
- Semantic question suggestion using embeddings.
- Multimodal input support (video/audio context).
- Active learning for low-confidence answers.
- Real-time performance dashboard (CPU/GPU usage, memory, FPS).
- Dockerized deployment.
- Advanced accessibility: voice selection, speed control, multilingual support.
- Context-aware answers via external knowledge bases.
- Customizable UI themes.

---

## 🛠️ Technology Stack

- **Languages:** Python 3.11
- **Frameworks & Libraries:** Streamlit, PyTorch, Hugging Face Transformers, OpenCV, Matplotlib, NumPy
- **Audio & Speech:** SpeechRecognition, gTTS
- **Deployment:** Streamlit on CPU, CUDA GPU, and Apple MPS
- **Version Control:** Git & GitHub

---

## 📜 License

MIT License – see `LICENSE` for details.

---

## 🙏 Acknowledgements

- Hugging Face Transformers for pre-trained VQA models.
- Streamlit for rapid, interactive UI development.
- OpenCV for computer vision functionalities.
- SpeechRecognition & gTTS for voice interaction.
- Matplotlib & NumPy for data visualization and computations.
- Contributors of `dandelin/vilt-b32-finetuned-vqa`.

---

**Author:** Arpan Neupane\
**Email:** [arpanneupane75@gmail.com](mailto\:arpanneupane75@gmail.com)

