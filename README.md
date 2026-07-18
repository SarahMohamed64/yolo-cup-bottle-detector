# Cup and Bottle Detection with YOLOv8

## Project overview

This project deploys the YOLOv8 object-detection model developed in ZAKA
Challenge 6. The trained model detects two classes:

- Bottle
- Cup

A user uploads an image through a Flask web interface. The application loads
the saved `best.pt` model, runs inference, draws bounding boxes and class labels,
counts the detected objects, and returns the annotated image.

## Final model results

The submitted notebook reported the following validation results:

| Metric | Result |
|---|---:|
| Precision | 0.921 |
| Recall | 0.814 |
| mAP50 | 0.883 |
| mAP50–95 | 0.679 |

The model performs best when cups and bottles are clearly visible and occupy a
reasonable portion of the image.

## Application workflow

```text
Image upload
    ↓
File validation
    ↓
YOLO preprocessing and inference
    ↓
Bounding boxes, labels, and confidence scores
    ↓
Annotated result image and object counts
```

## Project structure

```text
Challenge_9_YOLO_Object_Detection_Solution/
├── app.py
├── Dockerfile
├── requirements.txt
├── render.yaml
├── README.md
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── model/
│   └── best.pt
├── uploads/
├── outputs/
├── tests/
│   └── test_app.py
└── submission/
    ├── deployment_link.txt
    └── slides_link.txt
```

## Required model file

Run the export cell provided in `EXPORT_BEST_MODEL.md` at the end of the final
Challenge 6 notebook. Download `best.pt` and place it here:

```text
model/best.pt
```

The application cannot start without this file.

## Run locally

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Run with Docker

Build the image:

```bash
docker build -t cup-bottle-detector .
```

Run the container:

```bash
docker run --rm -p 5000:5000 cup-bottle-detector
```

Then open:

```text
http://localhost:5000
```

Check the health endpoint:

```text
http://localhost:5000/health
```

## Deploy on Render

1. Create a GitHub repository.
2. Upload the full project, including `model/best.pt`.
3. Sign in to Render and choose **New Web Service**.
4. Connect the GitHub repository.
5. Render should detect the included `render.yaml` or Dockerfile.
6. Use Docker as the runtime.
7. Deploy the service.
8. Open the generated public URL and test several images.
9. Add the final URL to `submission/deployment_link.txt`.

## Input validation

The application:

- accepts JPG, JPEG, PNG, and WEBP images;
- rejects files larger than 10 MB;
- verifies that the uploaded file is a real image;
- restricts confidence to a range of 0.05–0.95;
- deletes the temporary original upload after prediction.

## Limitations

- The model only recognizes cups and bottles.
- Small, hidden, blurred, or poorly lit objects may be missed.
- Objects with shapes similar to cups or bottles may cause false detections.
- The model was trained on a relatively small custom dataset.
- CPU hosting may make the first prediction slower than Colab GPU inference.

## Future improvements

- Collect more diverse images and difficult examples.
- Add more object classes.
- Improve recall by including small and partially hidden objects.
- Add batch-image and video detection.
- Store detection history in a database.
- Add downloadable result images.

## Security note

Do not include the Roboflow API key from the training notebook in GitHub or in
the deployment application. Deployment only requires the trained `best.pt`
file. Regenerate the exposed Roboflow key before sharing the notebook publicly.
