# Copy this whole file into one Kaggle Notebook cell. It does not generate source code.
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

# Edit these if auto-detection is not enough.
# Kaggle mounted dataset paths normally look like:
#   /kaggle/input/<dataset-slug>
# not /kaggle/input/datasets/<user>/<dataset-slug>/...
CODE_DATASET_DIR = None
PUBLIC_DATASET_DIR = None

KAGGLE_INPUT = Path("/kaggle/input")
WORK_REPO = Path("/kaggle/working/my_submission")
PUBLIC_DST = WORK_REPO / "public"


def short_tree(root: Path, max_files: int = 100) -> None:
    print(f"\nTree: {root}")
    count = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        depth = len(rel.parts) - 1
        if depth > 3:
            continue
        if count >= max_files:
            print("  ...")
            break
        print("  " + "  " * depth + rel.name + ("/" if path.is_dir() else ""))
        count += 1


def list_input() -> str:
    if not KAGGLE_INPUT.exists():
        return "Missing /kaggle/input"
    paths = [str(p) for p in sorted(KAGGLE_INPUT.rglob("*")) if len(p.relative_to(KAGGLE_INPUT).parts) <= 4]
    return "\n".join(paths) if paths else "No files under /kaggle/input"


def unzip_if_needed(path: Path) -> Path:
    if path.is_file() and path.suffix.lower() == ".zip":
        out = Path("/kaggle/working/_unzipped") / path.stem
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(out)
        return out
    return path


def require_path(path_str: str, kind: str) -> Path:
    path = unzip_if_needed(Path(path_str))
    if not path.exists():
        raise RuntimeError(
            f"Configured {kind} path does not exist: {path}\n\n"
            "Kaggle input listing:\n" + list_input()
        )
    return path


def is_code_repo(path: Path) -> bool:
    return path.is_dir() and (path / "train.py").exists() and (path / "predict.py").exists()


def is_public_dataset(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "annotations/train.json").exists()
        and (path / "annotations/val.json").exists()
        and (path / "train/images").exists()
        and (path / "val/images").exists()
    )


def find_code_dataset() -> Path:
    if CODE_DATASET_DIR:
        path = require_path(CODE_DATASET_DIR, "CODE_DATASET_DIR")
        if is_code_repo(path):
            return path
        nested = [p for p in path.rglob("*") if is_code_repo(p)]
        if nested:
            return sorted(nested, key=lambda x: len(x.parts))[0]
        raise RuntimeError(
            f"CODE_DATASET_DIR exists but does not contain train.py and predict.py: {path}\n\n"
            "Kaggle input listing:\n" + list_input()
        )

    candidates = []
    for path in KAGGLE_INPUT.rglob("*"):
        path = unzip_if_needed(path)
        if is_code_repo(path):
            candidates.append(path)
    if not candidates:
        raise RuntimeError(
            "Could not find code dataset containing train.py and predict.py.\n\n"
            "Kaggle input listing:\n" + list_input()
        )
    return sorted(candidates, key=lambda x: len(x.parts))[0]


def find_public_dataset() -> Path:
    if PUBLIC_DATASET_DIR:
        path = require_path(PUBLIC_DATASET_DIR, "PUBLIC_DATASET_DIR")
        if is_public_dataset(path):
            return path
        nested = [p for p in path.rglob("*") if is_public_dataset(p)]
        if nested:
            return sorted(nested, key=lambda x: len(x.parts))[0]
        raise RuntimeError(
            f"PUBLIC_DATASET_DIR exists but does not have annotations/train.json, annotations/val.json, train/images, val/images: {path}\n\n"
            "Kaggle input listing:\n" + list_input()
        )

    candidates = []
    for path in KAGGLE_INPUT.rglob("*"):
        path = unzip_if_needed(path)
        if is_public_dataset(path):
            candidates.append(path)
    if not candidates:
        raise RuntimeError(
            "Could not find public dataset with annotations/train.json, annotations/val.json, train/images, val/images.\n\n"
            "Kaggle input listing:\n" + list_input()
        )
    return sorted(candidates, key=lambda x: len(x.parts))[0]


def py_files_for_compile() -> list[str]:
    files = ["train.py", "predict.py"]
    files += [str(p.relative_to(WORK_REPO)) for p in sorted((WORK_REPO / "models").glob("*.py"))]
    files += [str(p.relative_to(WORK_REPO)) for p in sorted((WORK_REPO / "utils").glob("*.py"))]
    return files


code_src = find_code_dataset()
public_src = find_public_dataset()
print("Code dataset:", code_src)
print("Public dataset:", public_src)

if WORK_REPO.exists():
    shutil.rmtree(WORK_REPO)
shutil.copytree(code_src, WORK_REPO, ignore=shutil.ignore_patterns("public", "*.zip", "__pycache__"))

if PUBLIC_DST.exists():
    shutil.rmtree(PUBLIC_DST)
shutil.copytree(public_src, PUBLIC_DST)

short_tree(WORK_REPO)

subprocess.run(["python", "-m", "py_compile", *py_files_for_compile()], check=True, cwd=WORK_REPO)

subprocess.run([
    "python", "train.py",
    "--train_data", "./public/annotations/train.json",
    "--val_data", "./public/annotations/val.json",
    "--image_dir", "./public/train/images",
    "--val_image_dir", "./public/val/images",
    "--checkpoint_dir", "./models/",
    "--epochs", "30",
    "--batch_size", "2",
    "--img_size", "448",
    "--amp",
], check=True, cwd=WORK_REPO)

subprocess.run([
    "python", "predict.py",
    "--image_dir", "./public/val/images",
    "--output", "val_predictions.json",
    "--checkpoint", "./models/best.pth",
], check=True, cwd=WORK_REPO)

eval_tool = WORK_REPO / "public/tools/evaluate_predictions.py"
score_path = WORK_REPO / "val_score.json"
if eval_tool.exists():
    subprocess.run([
        "python", "public/tools/evaluate_predictions.py",
        "--ground_truth", "./public/annotations/val.json",
        "--predictions", "val_predictions.json",
        "--output", "val_score.json",
    ], check=True, cwd=WORK_REPO)
    print("\nval_score.json:")
    print(score_path.read_text())
else:
    print("No evaluate_predictions.py found; skipping external evaluation.")

zip_path = Path("/kaggle/working/my_submission.zip")
if zip_path.exists():
    zip_path.unlink()
shutil.make_archive(str(zip_path.with_suffix("")), "zip", WORK_REPO)

print("\nCreated repo:", WORK_REPO)
print("Best checkpoint:", WORK_REPO / "models/best.pth")
print("Validation predictions:", WORK_REPO / "val_predictions.json")
print("Validation score:", score_path if score_path.exists() else "not created")
print("Submission zip:", zip_path)
