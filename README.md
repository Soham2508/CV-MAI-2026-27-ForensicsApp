# ForensicsApp

A Tkinter desktop app for image forensics, built during the MSc Computer Vision
course. It goes from classical image processing to deep learning. Every course
topic is a plug-in tool that you open from the sidebar and run on the current image.

The app shell gives you:

- tool, image and results panels, with tools grouped by category in the sidebar;
- opening and exporting common image formats, with a fit-to-window preview;
- undo, redo and reset-to-original;
- parameter dialogs and background execution with a progress bar for slow tools.

## Quick start

You need Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py                      # or: python -m forensics_app
```

On some Linux distributions Tkinter is a separate package, for example
`sudo apt install python3-tk` on Ubuntu/Debian.

The student handout is [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md).

## Tools

| Category | Tools |
| --- | --- |
| Inspect & Analyze | Inspect image, Split color channels, Histogram |
| Color & Tone | Convert to grayscale, Contrast stretching, Histogram equalization, CLAHE, Swap color channels |
| Masking & Compositing | Apply textured mask |
| Template Matching | Normalized cross-correlation |
| Filtering & Edges | Skimage filters, Convolution, Canny edge detection, Edge overlay, Sharpen image |
| Matching & Descriptors | HOG visualization, Person detection with HOG, Corner detection, Descriptor extraction, Image matching, Best image match in directory |
| Face Analysis | Viola-Jones Trainer, Face Detection (Image), Webcam Face Detection, Eigenface / PCA Trainer, Face Recognition |
| Visual Vocabulary | Codebook Construction, Histogram Construction, Image Classification (bag of visual words) |
| CNN Classification | Train Classification CNN, CNN Image Classification, CNN Feature Projection (t-SNE / UMAP) |
| Deep Learning | YOLO Object Detection, Blood Cell Detection |
| Segmentation | UNet Segmentation (meal trays, binary and 43-class) |
| Vision-Language | CLIP Zero-Shot (classification, prompt/model comparison, folder search and evaluation) |

## Project layout

```
forensics_app/
  app.py, __main__.py   entry points
  core/                 ImageDocument (image state, undo/redo)
  ui/                   main window and image view
  tools/                one module per tool; registered in tools/__init__.py
  utils/                parameter dialog, background runner
  paths.py              PROJECT_ROOT, MODELS_DIR, DATASETS_DIR
models/                 trained models and small sample sets (committed)
datasets/               training data (git-ignored, see below)
notebooks/              training notebooks for YOLO and U-Net
scripts/                dataset helper scripts
tests/                  unittest suite
```

## Adding a tool

1. Create a module in `forensics_app/tools/` with a `ForensicsTool` subclass
   (`tools/base.py`). Set `tool_id`, `title`, `category` and `description`, and
   implement `run` so it returns a `ToolResult`.
2. Register an instance in `build_tool_registry()` in `forensics_app/tools/__init__.py`.
3. Add tests under `tests/`.

## Models and datasets

`models/` contains the trained artifacts the tools load by default: Viola-Jones
cascades, eigenface PCA and k-NN models, visual-word codebooks, CNN weights and
features, YOLO11n blood-cell models, U-Net tray models and the YuNet face
detector. It also has small sample sets so the tools can be demoed without the
full datasets. YOLO pretrained weights and CLIP weights are downloaded the first
time they are used, and those downloads are git-ignored.

`datasets/` is **not committed**. Put each dataset where the tools expect it:

| Path | Used by | Source |
| --- | --- | --- |
| `datasets/cifar10/` | CNN tools | downloaded automatically by torchvision |
| `datasets/lfw_faces/` | Eigenface trainer | exported from scikit-learn's `fetch_lfw_people` |
| `datasets/Caltech_101_subset/` | Visual Vocabulary tools | course-provided Caltech-101 subset |
| `datasets/blood_cell/` | `notebooks/train_yolo.ipynb`, Blood Cell Detection | [Roboflow blood-cell dataset](https://universe.roboflow.com/tumor-4iauk/blood-cell-st9na) (CC BY 4.0), COCO and YOLO exports |
| `datasets/tray/TrayDataset/` | `notebooks/train_unet.ipynb`, UNet Segmentation | unzip the course's `TrayDataset.zip` into `datasets/tray/` |
| `datasets/clip_eval/` | CLIP folder evaluation (default folder) | `python scripts/build_clip_eval_set.py`, using the Python version of CIFAR-10 in `datasets/cifar10/cifar-10-batches-py/` |

## Development

```
python -m unittest discover -s tests -v
ruff check .
python -m compileall forensics_app
```
