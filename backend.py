# backend.py
import torch
from transformers import AutoProcessor, AutoModelForVisualQuestionAnswering
from PIL import Image
import logging

# Configure logging to be visible in your console/terminal if needed
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Global variables for model and processor to be initialized once and managed by Streamlit's cache
# (These are mainly for internal use within the backend, Streamlit's @st.cache_resource handles global state)
_processor = None
_model = None
_device = None

def initialize_vqa_model(preferred_device_choice="auto"):
    """
    Initializes and returns the VQA processor, model, and device.
    Args:
        preferred_device_choice (str): Desired device ('cpu', 'cuda', 'mps', or 'auto' for intelligent selection).
    Returns:
        tuple: (processor, model, device)
    """
    global _processor, _model, _device

    logging.info(f"Attempting to initialize VQA model with preferred device: {preferred_device_choice}...")
    
    # Determine the actual device to use based on preference and availability
    if preferred_device_choice == "cuda" and torch.cuda.is_available():
        _device = torch.device("cuda")
        logging.info("Using CUDA (GPU) device as preferred.")
    elif preferred_device_choice == "mps" and torch.backends.mps.is_available():
        _device = torch.device("mps")
        logging.info("Using Apple Silicon (MPS) device as preferred.")
    elif preferred_device_choice == "cpu":
        _device = torch.device("cpu")
        logging.info("Using CPU device as preferred.")
    else: # Fallback to auto-detection if preferred not available or 'auto'
        if torch.cuda.is_available():
            _device = torch.device("cuda")
            logging.info("Falling back to CUDA (GPU) device (auto-detected).")
        elif torch.backends.mps.is_available():
            _device = torch.device("mps")
            logging.info("Falling back to Apple Silicon (MPS) device (auto-detected).")
        else:
            _device = torch.device("cpu")
            logging.info("Using CPU device (no GPU/MPS available).")

    model_name = "dandelin/vilt-b32-finetuned-vqa"
    
    try:
        _processor = AutoProcessor.from_pretrained(model_name)
        _model = AutoModelForVisualQuestionAnswering.from_pretrained(model_name).to(_device)
        _model.eval() # Set model to evaluation mode
        logging.info(f"Model '{model_name}' loaded successfully on {_device}.")
        return _processor, _model, _device
    except Exception as e:
        logging.error(f"Error loading VQA model from '{model_name}': {e}")
        raise # Re-raise the exception to be caught by the Streamlit app

def answer_multiple_questions(image: Image.Image, questions: list, processor, model, device, batch_size=1):
    """
    Answer multiple questions in batches for faster processing.
    Args:
        image (PIL.Image): The input image.
        questions (list): A list of question strings.
        processor: The ViltProcessor.
        model: The ViltForQuestionAnswering model.
        device: The device ('cpu', 'cuda', or 'mps') the model is on.
        batch_size (int): Number of questions to process in each batch.
    Returns:
        list: A list of dictionaries, each containing 'question', 'answer', 'confidence'.
    """
    if not questions:
        return []

    logging.info(f"Processing {len(questions)} questions with batch size {batch_size}.")
    
    answers_data = []
    
    try:
        # Process questions in batches
        for i in range(0, len(questions), batch_size):
            batch_questions = questions[i:i + batch_size]
            
            # Repeat the same image for all questions in the current batch
            batch_images = [image] * len(batch_questions)
            
            # Prepare inputs for the current batch and move to the device
            inputs = processor(batch_images, batch_questions, return_tensors="pt", padding=True).to(device)
            
            # Model inference
            with torch.no_grad(): # Disable gradient calculation for inference
                outputs = model(**inputs)
            
            # Compute predictions and confidences for the current batch
            probs = torch.softmax(outputs.logits, dim=-1)
            for j, question_in_batch in enumerate(batch_questions):
                pred_idx = outputs.logits[j].argmax().item()
                answer = model.config.id2label[pred_idx]
                confidence = probs[j, pred_idx].item()

                answers_data.append({
                    "question": question_in_batch,
                    "answer": answer,
                    "confidence": round(confidence, 4) # Round for cleaner display
                })
        
        logging.info("All batches processed.")
        return answers_data

    except Exception as e:
        logging.error(f"Error during batch VQA inference: {e}")
        # Return a list of error answers for each question in case of failure
        return [{"question": q, "answer": "Error processing question.", "confidence": 0.0} for q in questions]

# This part is mostly for local testing or if backend.py is run directly
if __name__ == "__main__":
    # Example usage for direct backend testing
    try:
        # Test with different device choices
        print("\n--- Testing on CPU ---")
        processor_cpu, model_cpu, device_cpu = initialize_vqa_model(preferred_device_choice="cpu")
        
        # Create a dummy image (e.g., a black square with a white circle)
        from PIL import ImageDraw
        dummy_image = Image.new('RGB', (200, 200), color = 'black')
        draw = ImageDraw.Draw(dummy_image)
        draw.ellipse((50, 50, 150, 150), fill='white', outline='white')
        
        test_questions = [
            "What color is the background?",
            "What shape is in the center?",
            "How many objects are there?",
            "Is it daytime or nighttime?"
        ]
        
        results_cpu = answer_multiple_questions(dummy_image, test_questions, processor_cpu, model_cpu, device_cpu, batch_size=2)
        print("Results (CPU, batch size 2):")
        for res in results_cpu:
            print(f"Q: {res['question']}")
            print(f"A: {res['answer']} (Confidence: {res['confidence']:.2f})\n")

        if torch.cuda.is_available():
            print("\n--- Testing on CUDA ---")
            processor_cuda, model_cuda, device_cuda = initialize_vqa_model(preferred_device_choice="cuda")
            results_cuda = answer_multiple_questions(dummy_image, test_questions, processor_cuda, model_cuda, device_cuda, batch_size=4)
            print("Results (CUDA, batch size 4):")
            for res in results_cuda:
                print(f"Q: {res['question']}")
                print(f"A: {res['answer']} (Confidence: {res['confidence']:.2f})\n")

        if torch.backends.mps.is_available():
            print("\n--- Testing on MPS ---")
            processor_mps, model_mps, device_mps = initialize_vqa_model(preferred_device_choice="mps")
            results_mps = answer_multiple_questions(dummy_image, test_questions, processor_mps, model_mps, device_mps, batch_size=1)
            print("Results (MPS, batch size 1):")
            for res in results_mps:
                print(f"Q: {res['question']}")
                print(f"A: {res['answer']} (Confidence: {res['confidence']:.2f})\n")

    except Exception as e:
        print(f"Failed to run backend test: {e}")