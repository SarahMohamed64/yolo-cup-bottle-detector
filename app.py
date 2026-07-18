import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "model" / "best.pt"))
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

model = None


def load_detection_model() -> None:
    """Load the trained YOLO model once when the Flask application starts."""
    global model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found at {MODEL_PATH}. "
            "Place the exported best.pt file inside the model folder."
        )

    model = YOLO(str(MODEL_PATH))


def allowed_file(filename: str) -> bool:
    """Return True when the uploaded filename has a supported extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_image(file_path: Path) -> None:
    """Verify that the uploaded file is a readable image."""
    try:
        with Image.open(file_path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc


def count_detections(result) -> dict:
    """Summarize detected Bottle and Cup objects from one YOLO result."""
    counts = {"Bottle": 0, "Cup": 0}

    if result.boxes is None or len(result.boxes) == 0:
        return counts

    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    for class_id in class_ids:
        class_name = result.names.get(class_id, str(class_id))
        counts[class_name] = counts.get(class_name, 0) + 1

    return counts


def run_detection(image_path: Path, confidence: float) -> tuple[str, dict, int]:
    """
    Run YOLO inference and save the annotated prediction image.

    Returns:
        output filename, class counts, and total detection count.
    """
    if model is None:
        raise RuntimeError("The detection model is not loaded.")

    results = model.predict(
        source=str(image_path),
        conf=confidence,
        imgsz=640,
        verbose=False,
    )

    result = results[0]
    annotated_image = result.plot()

    output_filename = f"detected_{uuid.uuid4().hex}.jpg"
    output_path = OUTPUT_FOLDER / output_filename

    from cv2 import imwrite

    if not imwrite(str(output_path), annotated_image):
        raise RuntimeError("The annotated image could not be saved.")

    counts = count_detections(result)
    total_detections = sum(counts.values())

    return output_filename, counts, total_detections


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result_image = None
    counts = None
    total_detections = None
    confidence = 0.25

    if request.method == "POST":
        confidence_text = request.form.get("confidence", "0.25")

        try:
            confidence = float(confidence_text)
        except ValueError:
            confidence = 0.25

        confidence = min(max(confidence, 0.05), 0.95)

        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            error = "Please choose an image before clicking Detect."
        elif not allowed_file(uploaded_file.filename):
            error = "Supported formats are JPG, JPEG, PNG, and WEBP."
        else:
            safe_name = secure_filename(uploaded_file.filename)
            extension = safe_name.rsplit(".", 1)[1].lower()
            input_filename = f"{uuid.uuid4().hex}.{extension}"
            input_path = UPLOAD_FOLDER / input_filename

            try:
                uploaded_file.save(input_path)
                validate_image(input_path)

                output_filename, counts, total_detections = run_detection(
                    input_path,
                    confidence,
                )
                result_image = output_filename
            except ValueError as exc:
                error = str(exc)
            except Exception:
                app.logger.exception("Object detection failed")
                error = "Detection failed. Please try another image."
            finally:
                if input_path.exists():
                    input_path.unlink()

    return render_template(
        "index.html",
        error=error,
        result_image=result_image,
        counts=counts,
        total_detections=total_detections,
        confidence=confidence,
    )


@app.route("/outputs/<path:filename>")
def output_file(filename):
    """Serve generated prediction images."""
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route("/health")
def health():
    """Deployment health endpoint used by hosting platforms."""
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": model is not None,
            "model_file": MODEL_PATH.name,
            "classes": ["Bottle", "Cup"],
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        error="The uploaded image is too large. Maximum size is 10 MB.",
        result_image=None,
        counts=None,
        total_detections=None,
        confidence=0.25,
    ), 413


load_detection_model()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
