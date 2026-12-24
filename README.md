# Cambodia Receipt Verification

Research prototype combining a multi-task EfficientNet-B0 image classifier,
PaddleOCR text/box extraction, OpenCV image comparison, and Tesseract OCR as a
baseline. Predictions are not proof that a receipt or transaction is genuine.

## Project layout

```text
.github/workflows/  GitHub Actions workflows
dataset/
  real-receipt/
    ABA/            Real ABA-layout receipt images
    ACLEDA/         Real ACLEDA-layout receipt images
  edited-receipt/
    ABA/            Edited ABA-layout receipt images
    ACLEDA/         Edited ACLEDA-layout receipt images
notebooks/          Exploration and experiment notebooks
src/                Training, prediction, OCR, and comparison code
requirements-paddle.txt  Optional PaddleOCR dependencies
models/
  checkpoints/      Intermediate training checkpoints
  final/            Final model artifacts
results/
  confusion_matrix/ Confusion matrix outputs
  plots/            Evaluation and experiment plots
  metrics/          Machine-readable evaluation metrics
config.py           Shared paths and project settings
requirements.txt    Python dependencies
Dockerfile          Container build definition
```

## Getting started

Use Python 3.11 or newer. Create and activate a virtual environment, then install
the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put images under both `dataset/real-receipt/<BANK_NAME>/` and
`dataset/edited-receipt/<BANK_NAME>/`. The folder name is the bank label and
the parent folder is the real/edited label. For example:

```text
dataset/
  real-receipt/ABA/receipt-001.jpg
  edited-receipt/ABA/receipt-001.jpg
  real-receipt/ACLEDA/receipt-002.jpg
  edited-receipt/ACLEDA/receipt-002.jpg
```

Use the same filename for an original and its edited version. The splitter keeps same-bank, same-stem files and byte-identical images in the
same split to reduce train/test leakage. Identical images with conflicting bank
or real/edited labels are rejected.
Give every image the correct label; the model learns the dataset labels, not
whether a bank processed a transaction.

The workspace dataset checked on 2026-11-16 contains 110 real ABA images, 100
real ACLEDA images, 100 edited ABA images, and 100 edited ACLEDA images. The
data is now balanced across these labels, but 410 images is still a small
research dataset. The code warns when fewer than 400 images are available;
meeting that threshold is not a reliability target. Collect varied,
independent, privacy-safe examples before drawing conclusions.

## Install

Install the base project dependencies:

```powershell
python -m pip install -r requirements.txt
```

For PaddleOCR, install its optional Python package and PaddlePaddle inference
engine:

```powershell
python -m pip install -r requirements-paddle.txt
```

On Windows CPU, PaddleOCR/PaddlePaddle 3.3.x may fail during inference with
`ConvertPirAttribute2RuntimeAttribute not support
[pir::ArrayAttribute<pir::DoubleAttribute>]`. The optional requirements pin a
3.2.x PaddleOCR/PaddleX stack and PaddlePaddle 3.2.2 as a compatibility
workaround. To switch an existing environment to those versions, run:

```powershell
python -m pip install --force-reinstall "paddleocr==3.2.0" "paddlex==3.2.1" "paddlepaddle==3.2.2"
```

PaddlePaddle wheels depend on your operating system and CPU/GPU setup. If that
command cannot find a compatible wheel, follow the current
[PaddleOCR installation guide](https://www.paddleocr.ai/latest/en/version3.x/installation.html)
to choose the right inference engine. The first PaddleOCR run may download
pretrained OCR models. Khmer recognition support depends on the selected
PaddleOCR model; use Tesseract with Khmer and English language data as a
comparison for Khmer text.

Tesseract is a separate application and is not installed by `pip`. Install
Tesseract and its `khm` and `eng` language data, then ensure `tesseract.exe` is
on `PATH` or set `TESSERACT_CMD`.

## Test PaddleOCR in Jupyter

Open `notebooks/05_ocr_test.ipynb` in VS Code or Jupyter using the same Python
environment where the optional PaddleOCR dependencies are installed. Change
`image_path` in the first code cell, then run the cells in order. This notebook
runs OCR only and shows the recognized text, per-region confidence scores, and
detected text boxes; it does not run the receipt classifier. If Khmer characters
display as boxes, install a Khmer Unicode font on Windows and restart Jupyter.
A font affects display only; Khmer recognition depends on the OCR model's
language support.

## Train the image model

Run from the project root:

```powershell
python -m src.train
```

EfficientNet-B0 shares its pretrained image backbone between two classifier
heads: one predicts the bank layout, and the other predicts the dataset label
`real` or `edited`. The backbone is frozen initially; the output heads are
trained on your labels. The saved model is
`models/final/efficientnet_b0_receipt_multitask.pth`.

The split is grouped by bank and filename stem. Keep original/edited versions
of each receipt named consistently so they do not appear in both training and
test data. Evaluation metrics and separate confusion matrices are written to
`results/`.

## Predict one image and optionally run OCR

Image-only predictions:

```powershell
python -m src.predict "dataset\real-receipt\ACLEDA\receipt-001.jpg"
```

Include PaddleOCR (text plus detected text-region coordinates):

```powershell
python -m src.predict "receipt.jpg" --ocr-engine paddle
```

Compare PaddleOCR with Tesseract:

```powershell
python -m src.predict "receipt.jpg" --ocr-engine both
```

PaddleOCR emits recognized regions and their coordinates. Tesseract output
includes raw text and heuristic amount, long-number, and date candidates.
Neither OCR engine guarantees correct extraction; review important fields
against trusted records.

## Compare a receipt with a reference

To inspect possible changes to an amount, name, or other receipt field, compare
the image with the original/reference image of that same receipt:

```powershell
python -m src.compare_receipts "dataset\edited-receipt\ACLEDA\ac_001.jpg" --reference "dataset\real-receipt\ACLEDA\ac_001.jpg"
```

The command aligns the images and saves a heatmap highlighting changed pixels
to `results/plots/receipt_comparison.png`. Use a separate output path when
keeping multiple comparisons:

```powershell
python -m src.compare_receipts "suspect.jpg" --reference "original.jpg" --output "results\plots\case-001.png"
```

The reference must be the genuine image of the same transaction. This tool
highlights visual differences; it does not decide which value is correct or
prove that a receipt is fraudulent. Different compression, cropping, and
lighting can also create differences. To verify the amount and recipient as
correct, compare them against trusted transaction records or the bank's own
confirmation.

## Extract receipt text with OCR

The OCR helper uses Tesseract, which must be installed separately from the
Python packages. Install Tesseract OCR and its Khmer (`khm`) and English
(`eng`) language data, then install the Python requirements. Confirm that
Tesseract is on `PATH`, or set `TESSERACT_CMD` to the full executable path.

```powershell
python -m src.ocr "dataset\real-receipt\ACLEDA\ac_001.jpg" --output "results\metrics\ac001-ocr.json"
```

The Tesseract command prints and optionally saves the raw OCR text and
heuristic candidates for amounts, long numbers, and dates. Khmer digits are
converted to Western digits in those candidates. Recipient names are not
reliably parsed into a separate field yet; review the raw OCR text.

To compare OCR text with trusted transaction details, create a JSON file such
as `expected.json`:

```json
{
  "amount": "10.00 USD",
  "recipient": "Example Recipient",
  "reference": "1234567890"
}
```

Then pass it to the OCR command:

```powershell
python -m src.ocr "receipt.jpg" --expected "expected.json"
```

This only reports whether each expected string appears in OCR text. OCR can
misread text, and a string match does not establish that the bank processed the
transaction. Confirm important values against a trusted transaction record.

Project paths and the default random seed are defined in `config.py`.

To train against a dataset stored elsewhere (such as mounted Google Drive in
Colab), set `RECEIPT_DATASET_DIR` to the directory containing
`real-receipt/` before starting Python. The model and results are written to
the project workspace.

The first training run downloads the pretrained EfficientNet-B0 weights. In a Colab
runtime, make both the project source and dataset available to the runtime; for
example, mount Drive and set `RECEIPT_DATASET_DIR` before importing
`src.train`. Prediction softmax scores are uncalibrated and should not be read
as probabilities that a bank label is correct.

## Dataset limitations

The workspace dataset checked on 2026-11-16 contains 110 real ABA images, 100
real ACLEDA images, 100 edited ABA images, and 100 edited ACLEDA images. This
remains a small research dataset, so evaluation scores are uncertain and are
not evidence of real-world reliability. Collect more independent examples per
bank, different phones, image quality, lighting, and layout variants before
relying on predictions.

The current real/edited classifier is only an experimental visual classifier.
AI-generated edits can create shortcuts specific to the generator or editing
workflow. It does not verify transaction status and must not be used as an
authenticity decision. Keep receipt images private; Git ignores the receipt
data folders.

## Detect and read receipt fields

The bank/real-edited classifier does not locate amount, date/time, recipient,
account number, or reference number. For that task, annotate field boxes first;
the existing OCR output alone does not provide these semantic labels.

Create `annotations/receipt_fields.json` in COCO detection format. Use field
categories named `amount`, `date_time`, `recipient`, `account_number`, and
`reference_number`. Export pixel-coordinate boxes as `[x, y, width, height]`;
each box should tightly cover one visible field value, not its nearby caption.
If a value is absent or unreadable, leave it unannotated. Include each image
once and use paths relative to the JSON file. For example, an image under
`dataset/real-receipt/ABA/receipt-001.jpg` can use
`../dataset/real-receipt/ABA/receipt-001.jpg`.

A minimal COCO annotation looks like:

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "../dataset/real-receipt/ABA/receipt-001.jpg",
      "width": 1080,
      "height": 1920
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [540, 920, 260, 70],
      "area": 18200,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "amount"},
    {"id": 2, "name": "date_time"},
    {"id": 3, "name": "recipient"},
    {"id": 4, "name": "account_number"},
    {"id": 5, "name": "reference_number"}
  ]
}
```

An annotation tool that exports COCO bounding-box JSON can be used. Keep the
category IDs and names consistent in the export. For Khmer receipts, annotate
the whole value region and install Tesseract with the Khmer (`khm`) and English
(`eng`) language data for OCR. Keep original and edited versions of the same
receipt under matching bank/stem names; the detector split groups those
versions together so they do not leak across train and test.

After annotating enough varied examples, train from the project root:

```powershell
python -m src.train_field_detector --annotations annotations/receipt_fields.json
```

This fine-tunes a pretrained Faster R-CNN field detector. Its saved checkpoint
is `models/final/receipt_field_detector.pth`; held-out test precision, recall,
and F1 are written to `results/metrics/field_detector_test_metrics.json`. The
detector returns field boxes; Tesseract reads each crop:

```powershell
python -m src.extract_fields "dataset\real-receipt\ABA\receipt-001.jpg"
```

Set `TESSERACT_CMD` if Tesseract is not on `PATH`. This pipeline is not ready to
train until a COCO annotation file exists. OCR and detector confidence are not
proof that extracted values are correct; verify important fields against
trusted transaction records. Only annotate and upload receipt images when
their privacy and storage are acceptable.

## Docker

Build the image with:

```powershell
docker build -t cambodia-receipt-verification .
```

The container's default command runs the bank-layout training entry point.
