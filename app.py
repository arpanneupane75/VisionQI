import streamlit as st
# Ensure matplotlib is installed: pip install matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch # To check for CUDA and MPS availability

# Import your updated backend functions
from backend import answer_multiple_questions, initialize_vqa_model 

import cv2
from PIL import Image
import json
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
import time
import speech_recognition as sr
from gtts import gTTS
import os
import tempfile

# ------------------------- Page Config -------------------------
st.set_page_config(page_title="VQA Live System", layout="wide", initial_sidebar_state="collapsed")
st.title("📸 Advanced Continuous Live Visual Question Answering (VQA)")

# ------------------------- Global Constants & Session State Initialization -------------------------
# Initialize session state variables if they don't exist
if "cap" not in st.session_state:
    st.session_state.cap = None
if "live_chat" not in st.session_state:
    st.session_state.live_chat = []
if "last_frame_id" not in st.session_state:
    st.session_state.last_frame_id = None
if "last_processed_frame" not in st.session_state: # Stores the last successfully processed PIL image
    st.session_state.last_processed_frame = None
if "last_answer_text" not in st.session_state:
    st.session_state.last_answer_text = ""
if "webcam_active" not in st.session_state:
    st.session_state.webcam_active = False
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "questions_text_input" not in st.session_state: # For live tab questions
    st.session_state.questions_text_input = ""
if "upload_questions_text_input" not in st.session_state: # For upload tab questions
    st.session_state.upload_questions_text_input = ""
if "upload_chat_results" not in st.session_state: # For upload tab results
    st.session_state.upload_chat_results = []
if "device_choice" not in st.session_state:
    # Set default device choice based on availability
    if torch.cuda.is_available():
        st.session_state.device_choice = "GPU (if available)"
    elif torch.backends.mps.is_available():
        st.session_state.device_choice = "Apple Silicon (MPS if available)"
    else:
        st.session_state.device_choice = "CPU"
if "confidence_threshold" not in st.session_state:
    st.session_state.confidence_threshold = 0.5
if "batch_size_setting" not in st.session_state:
    st.session_state.batch_size_setting = 1 # Default batch size

# URLs for placeholder images
WEBCAM_PLACEHOLDER_URL = "https://via.placeholder.com/640x480?text=Webcam+Analysis+Feed"
UPLOAD_PLACEHOLDER_URL = "https://via.placeholder.com/640x480?text=Upload+Image+Here"


# ------------------------- Model Loading (with st.status for professionalism) -------------------------
@st.cache_resource
def load_vqa_model(device_choice_str):
    """
    Loads the VQA model, mapping Streamlit's device string to backend's expectation.
    Uses st.status for a polished loading experience.
    """
    # Map Streamlit's display string to backend's expected device string
    backend_device_arg = "cpu" # Default to CPU
    if device_choice_str == "GPU (if available)":
        if torch.cuda.is_available():
            backend_device_arg = "cuda"
        elif torch.backends.mps.is_available(): # Fallback to MPS if GPU requested but not available
            backend_device_arg = "mps"
    elif device_choice_str == "Apple Silicon (MPS if available)":
        if torch.backends.mps.is_available():
            backend_device_arg = "mps"
        elif torch.cuda.is_available(): # Fallback to CUDA if MPS requested but not available
            backend_device_arg = "cuda"
    
    with st.status(f"Loading VQA model on `{backend_device_arg}`...", expanded=True) as model_status_box:
        try:
            # Call backend function with the mapped device string
            processor, model, device = initialize_vqa_model(backend_device_arg)
            model_status_box.update(label=f"VQA model loaded successfully on `{device}`!", state="complete", expanded=False)
            st.session_state.model_loaded = True
            return processor, model, device
        except Exception as e:
            model_status_box.update(label=f"Failed to load VQA model: {e}", state="error", expanded=True)
            st.error(f"VQA model failed to load. Please check your `backend.py` file, dependencies, and selected device: {e}")
            st.session_state.model_loaded = False
            st.stop() # Stop the app if model fails to load

# The model is loaded based on the current device choice setting
# This call passes the current device choice from session state
processor, model, device = load_vqa_model(st.session_state.device_choice)

# ------------------------- Helper Functions -------------------------
def confidence_bar(conf, threshold=0.5):
    """Return a color-coded progress bar as HTML, indicating if it meets threshold"""
    if conf > 0.85:
        color = "green"
    elif conf > 0.6:
        color = "yellow"
    else:
        color = "red"
    
    # Add a thicker border to indicate if it meets the confidence threshold
    border_style = "2px solid #1f77b4" if conf >= threshold else "1px solid #ccc" # Blue border if above threshold

    conf_percent = round(conf * 100, 1)
    return f'<div style="width:{conf*100}%; background-color:{color}; height:15px; border-radius:5px; border: {border_style};" title="Confidence: {conf_percent}%"></div>'

def process_questions_and_update_chat(image, questions, processor, model, device, batch_size, chat_history_key="live_chat"):
    """
    Batch process questions for an image and update chat history.
    This function now explicitly accepts processor, model, device, and batch_size.
    """
    if not questions:
        return [], 0.0

    start_time = time.time()
    # Pass the batch_size to the backend function
    results = answer_multiple_questions(image, questions, processor, model, device, batch_size=batch_size)
    inference_time = time.time() - start_time

    for r in results:
        r["timestamp"] = datetime.now().strftime("%H:%M:%S")
        r["inference_time_for_frame"] = inference_time 

    # Update session state history
    if chat_history_key == "live_chat":
        max_live_history = 20 # Keep only recent history for live feed
        st.session_state[chat_history_key] = results + st.session_state[chat_history_key]
        st.session_state[chat_history_key] = st.session_state[chat_history_key][:max_live_history]
    else: # For uploaded image, just set the results
        st.session_state[chat_history_key] = results
    
    # Store the answer to the first question that meets the confidence threshold for TTS
    if results:
        tts_answer = next((r['answer'] for r in results if r['confidence'] >= st.session_state.confidence_threshold), None)
        st.session_state.last_answer_text = tts_answer if tts_answer else "" 
    else:
        st.session_state.last_answer_text = ""

    return results, inference_time

def record_audio_question():
    r = sr.Recognizer()
    st.info("Listening for your question...")
    try:
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source)
            audio = r.listen(source, timeout=5, phrase_time_limit=10) # Listen for up to 10 seconds of speech
        st.success("Processing audio...")
        text = r.recognize_google(audio)
        
        # Append spoken question to the existing questions text area if it's new
        current_questions = [q.strip() for q in st.session_state.questions_text_input.split("\n") if q.strip()]
        if text.strip() and text.strip().lower() not in [q.lower() for q in current_questions]: # Case-insensitive check
            current_questions.append(text.strip())
            st.session_state.questions_text_input = "\n".join(current_questions)
            st.toast(f"Added: \"{text}\"", icon="🎤")
        else:
            st.toast("No new unique speech detected or question already exists.", icon="⚠️")
        st.rerun() # Rerun to update the text area immediately
        return text
    except sr.WaitTimeoutError:
        st.warning("No speech detected. Please try again.")
        return ""
    except sr.UnknownValueError:
        st.warning("Could not understand audio. Please speak clearly.")
        return ""
    except sr.RequestError as e:
        st.error(f"Could not request results from Google Speech Recognition service; {e}")
        return ""
    except Exception as e:
        st.error(f"An unexpected error occurred during audio recording: {e}")
        return ""

def speak_answer(text):
    if not text:
        st.warning("No answer to speak yet, or the answer did not meet the set confidence threshold.")
        return
    try:
        tts = gTTS(text=text, lang='en')
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tts.save(fp.name)
            audio_path = fp.name
        
        st.audio(audio_path, format="audio/mp3", start_time=0)
        os.remove(audio_path) # Clean up the temporary file
    except Exception as e:
        st.error(f"Error converting text to speech: {e}")

# ------------------------- Default Questions & Suggestions -------------------------
default_questions_list = [
    
]

suggested_questions = [
    "Describe the scene.", "What is the dominant color?", "Is the scene indoors or outdoors?",
    "Are there any animals?", "What is the person's expression?", "What is the lighting like?",
    "Are there any vehicles?", "What is the main activity?", "Are there any text signs?",
    "What is the approximate age of the person?", "What is the background like?", "Is anyone smiling?",
    "What is the person holding?", "What time of day is it?", "Are there plants or flowers?",
    "What is the texture of the surface?", "Are there any reflections?", "Is the person sitting or standing?",
    "Are there multiple people interacting?", "What objects are partially visible?", "Is there any food present?",
    "Are there any electronic devices visible?", "Is there a natural landscape or urban setting?",
    "What is the emotion of the person?", "Are any hands visible and what are they doing?", "Are there shadows?",
    "Are the people wearing hats or headgear?", "Are there books or papers?", "Is there water in the scene?",
    "Is there any text on clothing?", "Are there any pets?", "What is the orientation of the main object?",
    "Is the main subject in focus or blurred?", "Are there bright colors or muted tones?",
    "Are there accessories like watches or jewelry?", "Are there doors, windows, or furniture?",
    "Is there a mirror or reflective surface?", "Is someone pointing or gesturing?", "Is the background busy or simple?",
    "Are vehicles moving or parked?", "Are there any animals interacting with people?", "Is the person looking at the camera?",
    "Are there any signs of motion?", "Are objects overlapping?", "Is there symmetry in the scene?",
    "Are there any shadows cast by objects?", "Are there multiple light sources?", "Are there any sports equipment?",
    "Are there any visible tools or instruments?", "What materials are objects made of?",
    "Are there signs of weather like rain or snow?", "Are there any patterns on clothes or objects?",
]

# Set default questions if empty for first run (handles app restart)
if not st.session_state.questions_text_input:
    st.session_state.questions_text_input = "\n".join(default_questions_list)
if not st.session_state.upload_questions_text_input:
    st.session_state.upload_questions_text_input = "\n".join(default_questions_list)

# ------------------------- Tabs -------------------------
tab1, tab2, tab3 = st.tabs(["Live Webcam Q&A", "Upload Image Q&A", "Settings & Information"])

# ------------------------- Tab 1: Live Webcam Q&A -------------------------
with tab1:
    st.header("Continuous Live Webcam Q&A (Background Analysis)")

    st.markdown("---")
    st.subheader("1. Control Webcam Feed")
    webcam_control_col1, webcam_control_col2, webcam_status_col = st.columns([0.3, 0.3, 0.4])
    with webcam_control_col1:
        start_webcam = st.button("▶️ Start Webcam Analysis", use_container_width=True)
    with webcam_control_col2:
        stop_webcam = st.button("⏹️ Stop Webcam Analysis", use_container_width=True)
    with webcam_status_col:
        status_color = "green" if st.session_state.webcam_active else "red"
        st.markdown(f"**Status:** <span style='color:{status_color}; font-size:1.2em;'>●</span> {'Active (Analyzing)' if st.session_state.webcam_active else 'Inactive'}", unsafe_allow_html=True)


    if start_webcam and not st.session_state.webcam_active:
        st.session_state.cap = cv2.VideoCapture(0)
        if st.session_state.cap.isOpened():
            st.session_state.webcam_active = True
            st.session_state.live_chat = [] # Clear chat on new start
            st.session_state.last_processed_frame = None # Clear old frame on new start
            st.toast("Webcam analysis started! Processing frames...", icon="🚀")
            st.rerun() # Rerun to start the feed
        else:
            st.error("Could not access webcam. Please check permissions and ensure it's not in use by another application.")
            st.session_state.webcam_active = False

    if stop_webcam and st.session_state.webcam_active:
        if st.session_state.cap:
            st.session_state.cap.release()
            st.session_state.cap = None
        st.session_state.webcam_active = False
        st.toast("Webcam analysis stopped!", icon="🛑")
        st.session_state.live_chat = [] # Clear chat
        st.session_state.last_processed_frame = None # Clear last frame
        st.rerun() # Rerun to ensure state updates and webcam display clears

    st.markdown("---")
    st.subheader("2. Enter Your Questions")
    
    question_input_container = st.container()
    with question_input_container:
        col_q_input, col_q_speech = st.columns([0.7, 0.3])
        with col_q_input:
            questions_text = st.text_area(
                "Type questions (one per line):",
                key="live_questions_textarea",
                value=st.session_state.questions_text_input,
                height=150
            )
        
        with col_q_speech:
            st.markdown("<br>", unsafe_allow_html=True) # Add some vertical space
            if st.button("🎤 Ask with Voice", help="Click to record your question and add it to the list.", use_container_width=True):
                record_audio_question() # This function updates st.session_state.questions_text_input and triggers rerun

    col_clear_questions, col_filler_q_live = st.columns([0.3, 0.7])
    with col_clear_questions:
        if st.button("🗑️ Clear All Questions", key="clear_live_questions", use_container_width=True):
            st.session_state.questions_text_input = "\n".join(default_questions_list)
            st.toast("Questions reset to default!", icon="✅")
            st.rerun() # Rerun to update the textarea immediately

    with st.expander("💡 Show Suggested Questions"):
        q_cols = st.columns(3)
        for i, sq in enumerate(suggested_questions):
            with q_cols[i % 3]:
                if st.button(sq, key=f"suggested_q_live_{i}", use_container_width=True):
                    current_questions = [q.strip() for q in st.session_state.questions_text_input.split("\n") if q.strip()]
                    if sq.lower() not in [q.lower() for q in current_questions]: # Only add if unique (case-insensitive)
                        current_questions.append(sq)
                    st.session_state.questions_text_input = "\n".join(current_questions)
                    st.rerun() # Rerun to update the textarea

    # Ensure questions list is always fresh based on text area content
    questions = [q.strip() for q in st.session_state.questions_text_input.split("\n") if q.strip()]
    if not questions:
        questions = default_questions_list # Fallback to default if empty or cleared

    st.markdown("---")
    st.subheader("3. Webcam Analysis Status and Q&A Chat")

    # This area will show the status or a placeholder, NOT the live video itself
    analysis_status_area = st.empty() 
    chat_display_area = st.container()

    if st.session_state.webcam_active:
        # Auto-refresh only when the webcam is supposed to be active
        st_autorefresh(interval=1000, key="live_refresh", limit=None) # Refresh every 1 second

        # Attempt to read frame from webcam
        ret, frame = st.session_state.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            
            # Update last_processed_frame with the newest successful frame (for internal use)
            st.session_state.last_processed_frame = img_pil
            st.session_state.last_frame_id = hash(img_pil.tobytes())

            # Show status instead of the video feed
            with analysis_status_area.status("Webcam is active and processing frames...", expanded=False) as status_box:
                chat_results, inference_time = process_questions_and_update_chat(
                    st.session_state.last_processed_frame, questions, 
                    processor, model, device, st.session_state.batch_size_setting, # Pass model/device/batch_size
                    "live_chat"
                )
                status_box.update(label=f"Analysis complete for last frame! Inference Time: {inference_time:.2f}s", state="complete")

        else:
            # If ret is False, but webcam was active, it means frame capture failed.
            # Display a warning in the status area
            analysis_status_area.warning("Failed to capture new webcam frame. Check camera connection or permissions. Displaying last analysis results.")
            
            # Also ensure the camera object is released if it's truly broken
            if st.session_state.cap and not st.session_state.cap.isOpened():
                st.session_state.cap.release()
                st.session_state.cap = None
                st.session_state.webcam_active = False 
                st.toast("Webcam connection lost!", icon="❗")
                st.rerun() 

    else: # Webcam is not active
        analysis_status_area.image(WEBCAM_PLACEHOLDER_URL, caption="Webcam Analysis Area", use_container_width=True)
        st.info("Webcam analysis is currently inactive. Click '▶️ Start Webcam Analysis' to begin.")
        if st.session_state.cap:
             st.session_state.cap.release()
             st.session_state.cap = None

    # Display chat (reversed to show latest at top)
    chat_display_area.empty() # Clear previous chat display to avoid duplication
    with chat_display_area:
        if st.session_state.live_chat:
            last_inference_time = st.session_state.live_chat[0].get('inference_time_for_frame', 0.0)
            st.markdown(f"**Inference Time for last frame:** {last_inference_time:.2f} seconds")
            st.markdown("---")
            
            for idx, item in enumerate(st.session_state.live_chat):
                # Apply confidence threshold for display
                if item['confidence'] >= st.session_state.confidence_threshold:
                    st.markdown(f"**Q [{item['timestamp']}]:** {item['question']}")
                    st.markdown(f"**A:** {item['answer']} (Confidence: {item['confidence']*100:.1f}%)")
                    st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                    st.markdown("---") # Separator
                else:
                    st.markdown(f"<span style='color:grey;'>**Q [{item['timestamp']}]:** {item['question']}</span>", unsafe_allow_html=True)
                    st.markdown(f"<span style='color:grey;'>**A:** (Confidence too low: {item['confidence']*100:.1f}%)</span>", unsafe_allow_html=True)
                    st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                    st.markdown("---")

            # Action buttons for chat
            col_speak, col_clear_chat, col_download_chat = st.columns([0.2, 0.2, 0.6])
            with col_speak:
                if st.button("🔊 Speak Last Answer", key="speak_live_answer", use_container_width=True):
                    speak_answer(st.session_state.last_answer_text)
            with col_clear_chat:
                if st.button("🧹 Clear Live Chat", key="clear_live_chat", use_container_width=True):
                    st.session_state.live_chat = []
                    st.toast("Live chat cleared!", icon="🧹")
                    st.rerun() 
            with col_download_chat:
                json_data = json.dumps(st.session_state.live_chat, indent=4)
                st.download_button(
                    label="Download Live Chat JSON",
                    data=json_data,
                    file_name=f"vqa_live_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
        else:
            if st.session_state.webcam_active:
                st.info("Waiting for first analysis results or new questions...")
            else:
                st.info("Live Q&A chat will appear here once webcam analysis is started and questions are processed.")


# ------------------------- Tab 2: Upload Image Q&A -------------------------
with tab2:
    st.header("Image Upload Q&A")

    st.markdown("---")
    st.subheader("1. Upload Your Image")
    img_file = st.file_uploader("Choose an image file", type=["png", "jpg", "jpeg"])
    
    # Display uploaded image or a placeholder
    if img_file:
        img_pil = Image.open(img_file)
        st.image(img_pil, caption="Uploaded Image", use_container_width=True)
    else:
        st.image(UPLOAD_PLACEHOLDER_URL, caption="Image Placeholder", use_container_width=True)
        # Clear any previous results if no image is currently uploaded
        st.session_state.upload_chat_results = []


    if img_file: # Only show question input and processing options if an image is uploaded
        st.markdown("---")
        st.subheader("2. Enter Your Questions")
        questions_text_upload = st.text_area(
            "Type questions (one per line):",
            key="upload_questions_textarea",
            value=st.session_state.upload_questions_text_input,
            height=150
        )

        col_clear_upload_q, col_filler_upload_q = st.columns([0.3, 0.7])
        with col_clear_upload_q:
            if st.button("🗑️ Clear All Questions", key="clear_upload_questions", use_container_width=True):
                st.session_state.upload_questions_text_input = "\n".join(default_questions_list)
                st.toast("Questions reset to default!", icon="✅")
                st.rerun() 

        with st.expander("💡 Show Suggested Questions"):
            q_cols_upload = st.columns(3)
            for i, sq in enumerate(suggested_questions):
                with q_cols_upload[i % 3]:
                    if st.button(sq, key=f"suggested_q_upload_{i}", use_container_width=True):
                        current_questions = [q.strip() for q in st.session_state.upload_questions_text_input.split("\n") if q.strip()]
                        if sq.lower() not in [q.lower() for q in current_questions]:
                            current_questions.append(sq)
                        st.session_state.upload_questions_text_input = "\n".join(current_questions)
                        st.rerun() 

        questions_upload = [q.strip() for q in questions_text_upload.split("\n") if q.strip()]
        if not questions_upload:
            questions_upload = default_questions_list # Fallback to default if empty

        st.markdown("---")
        st.subheader("3. Process Image and View Results")
        if st.button("✨ Process Image and Answer Questions", use_container_width=True):
            if questions_upload:
                with st.status("Analyzing image and answering questions...", expanded=True) as status_box_upload:
                    chat_results, inference_time = process_questions_and_update_chat(
                        img_pil, questions_upload, processor, model, device, st.session_state.batch_size_setting, 
                        "upload_chat_results"
                    )
                
                status_box_upload.update(label="Processing complete!", state="complete", expanded=False)
                st.success("Analysis complete!")
                st.markdown(f"**Total Inference Time:** {inference_time:.2f} seconds")

                if chat_results:
                    # Display confidence histogram
                    confidences = [item['confidence'] for item in chat_results if item['confidence'] is not None] # Filter out None/error confidences
                    if confidences:
                        fig, ax = plt.subplots(figsize=(7, 4))
                        ax.hist(confidences, bins=np.arange(0, 1.01, 0.1), edgecolor='black', alpha=0.7)
                        ax.axvline(st.session_state.confidence_threshold, color='red', linestyle='dashed', linewidth=1.5, label=f'Threshold ({st.session_state.confidence_threshold:.2f})')
                        ax.set_title("Distribution of Answer Confidences")
                        ax.set_xlabel("Confidence Score")
                        ax.set_ylabel("Number of Answers")
                        ax.set_xticks(np.arange(0, 1.1, 0.1))
                        ax.legend()
                        st.pyplot(fig) # Display the plot
                        plt.close(fig) # Close the figure to free memory
                    
                    st.markdown("---")
                    st.subheader("Detailed Q&A Results:")
                    st.session_state.last_answer_text = chat_results[0]['answer'] # Update last answer for TTS
                    for idx, item in enumerate(chat_results, 1):
                        # Apply confidence threshold here for display
                        if item['confidence'] >= st.session_state.confidence_threshold:
                            st.markdown(f"**Q{idx} [{item['timestamp']}]:** {item['question']}")
                            st.markdown(f"**A{idx}:** {item['answer']} (Confidence: {item['confidence']*100:.1f}%)")
                            st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                            st.markdown("---")
                        else:
                            st.markdown(f"<span style='color:grey;'>**Q{idx} [{item['timestamp']}]:** {item['question']}</span>", unsafe_allow_html=True)
                            st.markdown(f"<span style='color:grey;'>**A{idx}:** (Confidence too low: {item['confidence']*100:.1f}%)</span>", unsafe_allow_html=True)
                            st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                            st.markdown("---")

                    # Action buttons for upload results
                    col_speak_upload, col_clear_upload_results, col_download_upload_chat = st.columns([0.25, 0.25, 0.5])
                    with col_speak_upload:
                        if st.button("🔊 Speak Last Answer", key="speak_upload_answer", use_container_width=True):
                            speak_answer(st.session_state.last_answer_text)
                    with col_clear_upload_results:
                        if st.button("🧹 Clear Results", key="clear_upload_results", use_container_width=True):
                            st.session_state.upload_chat_results = []
                            st.toast("Upload results cleared!", icon="🧹")
                            st.rerun()
                    with col_download_upload_chat:
                        json_data = json.dumps(st.session_state.upload_chat_results, indent=4)
                        st.download_button(
                            label="Download Image Chat JSON",
                            data=json_data,
                            file_name=f"vqa_image_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                else:
                    st.info("No answers generated for the provided questions.")
            else:
                st.warning("Please enter questions before processing the image.")
        elif st.session_state.upload_chat_results: # If results already exist from a previous run, display them
            st.subheader("Previous Q&A Results:")
            last_inference_time_upload = st.session_state.upload_chat_results[0].get('inference_time_for_frame', 0.0)
            st.markdown(f"**Total Inference Time:** {last_inference_time_upload:.2f} seconds")

            # Display confidence histogram for previous results
            confidences = [item['confidence'] for item in st.session_state.upload_chat_results if item['confidence'] is not None]
            if confidences:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.hist(confidences, bins=np.arange(0, 1.01, 0.1), edgecolor='black', alpha=0.7)
                ax.axvline(st.session_state.confidence_threshold, color='red', linestyle='dashed', linewidth=1.5, label=f'Threshold ({st.session_state.confidence_threshold:.2f})')
                ax.set_title("Distribution of Answer Confidences")
                ax.set_xlabel("Confidence Score")
                ax.set_ylabel("Number of Answers")
                ax.set_xticks(np.arange(0, 1.1, 0.1))
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("---")
            st.subheader("Detailed Q&A Results:")
            for idx, item in enumerate(st.session_state.upload_chat_results, 1):
                if item['confidence'] >= st.session_state.confidence_threshold:
                    st.markdown(f"**Q{idx} [{item['timestamp']}]:** {item['question']}")
                    st.markdown(f"**A{idx}:** {item['answer']} (Confidence: {item['confidence']*100:.1f}%)")
                    st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                    st.markdown("---")
                else:
                    st.markdown(f"<span style='color:grey;'>**Q{idx} [{item['timestamp']}]:** {item['question']}</span>", unsafe_allow_html=True)
                    st.markdown(f"<span style='color:grey;'>**A{idx}:** (Confidence too low: {item['confidence']*100:.1f}%)</span>", unsafe_allow_html=True)
                    st.markdown(confidence_bar(item['confidence'], st.session_state.confidence_threshold), unsafe_allow_html=True)
                    st.markdown("---")
            
            col_speak_upload, col_clear_upload_results, col_download_upload_chat = st.columns([0.25, 0.25, 0.5])
            with col_speak_upload:
                if st.button("🔊 Speak Last Answer", key="speak_upload_answer_again", use_container_width=True): 
                    speak_answer(st.session_state.last_answer_text)
            with col_clear_upload_results:
                if st.button("🧹 Clear Results", key="clear_upload_results_again", use_container_width=True): 
                    st.session_state.upload_chat_results = []
                    st.toast("Upload results cleared!", icon="🧹")
                    st.rerun()
            with col_download_upload_chat:
                json_data = json.dumps(st.session_state.upload_chat_results, indent=4)
                st.download_button(
                    label="Download Image Chat JSON",
                    data=json_data,
                    file_name=f"vqa_image_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )


# ------------------------- Tab 3: Settings & Information -------------------------
with tab3:
    st.header("System Settings & Information")
    st.markdown("""
    This system demonstrates **Visual Question Answering (VQA)** in a highly interactive and real-time environment.
    It leverages state-of-the-art deep learning models to understand images and answer natural language questions about their content.

    ### Key Features:
    -   **Continuous Live Webcam Q&A (Background Analysis)**: Real-time analysis of webcam feed, providing answers as the scene changes, without displaying the video.
    -   **Image Upload Q&A**: Upload an image and ask specific questions about it.
    -   **Voice Input for Questions**: Speak your questions directly to the system using your microphone.
    -   **Text-to-Speech Answers**: Listen to the AI's answers read aloud for an enhanced auditory experience.
    -   **Performance Metrics**: See the inference time for each frame/image, giving insight into processing speed.
    -   **Confidence Scoring & Filtering**: Each answer comes with a confidence score, visualized with a color-coded bar (Green: High, Yellow: Medium, Red: Low). You can filter answers based on a minimum confidence.
    -   **Batch Processing Control**: Optimize inference speed by adjusting the number of questions processed simultaneously.
    -   **Confidence Distribution Analysis**: For uploaded images, view a histogram of answer confidences to understand model uncertainty.
    -   **JSON Export**: Download all Q&A data for analysis or logging.
    -   **User-Friendly Interface**: Built with Streamlit for intuitive interaction.

    This system is designed to showcase robust VQA capabilities, highlighting aspects critical for **Master's level Data Science projects**, including model deployment considerations, performance optimization, and result interpretability.
    """)
    st.markdown("---")
    st.subheader("System Configuration")

    # Inference Device Selection
    device_options = ["CPU"]
    if torch.cuda.is_available():
        device_options.append("GPU (if available)")
    if torch.backends.mps.is_available():
        device_options.append("Apple Silicon (MPS if available)")
    
    # Ensure current choice is in options, default to CPU if not
    if st.session_state.device_choice not in device_options:
        st.session_state.device_choice = "CPU" if "CPU" in device_options else device_options[0] # Ensure valid initial selection

    new_device_choice = st.radio(
        "**Select Inference Device:**",
        device_options,
        index=device_options.index(st.session_state.device_choice), # Set initial value
        key="device_selector",
        help="Choose a device for VQA model inference. GPU/MPS can significantly speed up processing if available."
    )
    if new_device_choice != st.session_state.device_choice:
        st.session_state.device_choice = new_device_choice
        st.toast(f"Device choice changed to {new_device_choice}. Model will reload.", icon="⚙️")
        st.cache_resource.clear() # Clear cache to force model reload with new device
        st.rerun() # Rerun the app to apply the new setting and reload model

    # Confidence Threshold Slider
    new_confidence_threshold = st.slider(
        "**Minimum Confidence to Display Answer:**",
        0.0, 1.0, st.session_state.confidence_threshold, 0.05,
        key="conf_slider",
        help="Answers with a confidence score below this threshold will be greyed out in the chat and not spoken."
    )
    if new_confidence_threshold != st.session_state.confidence_threshold:
        st.session_state.confidence_threshold = new_confidence_threshold
        st.toast(f"Confidence threshold set to {new_confidence_threshold*100:.0f}%", icon="📊")
        # No rerun needed here, as display logic handles it

    # Batch Size Slider
    new_batch_size = st.slider(
        "**VQA Batch Size (questions per inference run):**",
        1, 10, st.session_state.batch_size_setting, 1,
        key="batch_slider",
        help="Larger batch sizes can improve performance, especially on GPU, by processing multiple questions simultaneously. This directly affects the `answer_multiple_questions` function in `backend.py`."
    )
    if new_batch_size != st.session_state.batch_size_setting:
        st.session_state.batch_size_setting = new_batch_size
        st.toast(f"Batch size set to {new_batch_size}", icon="🏎️")
        # No rerun needed immediately, setting will be used on next inference

    st.markdown("---")
    st.subheader("Current System Status")
    st.info(f"**VQA Model Status:** {'✅ Loaded successfully' if st.session_state.model_loaded else '❌ Not Loaded'}")
    st.info(f"**Inference Device in Use:** `{device}`") # Show actual device model is on (from backend)
    st.info(f"**Webcam Status:** {'Active (Analyzing)' if st.session_state.webcam_active else 'Inactive'}")