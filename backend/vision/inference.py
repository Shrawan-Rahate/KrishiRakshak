"""Local tomato-only inference and image decoding."""
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

CLASSES = ("Healthy", "Early Blight", "Late Blight")
LOCAL = Path(__file__).resolve().parents[2] / "private/vision"
MAX_BYTES = 5 * 1024 * 1024
THRESHOLD = 0.70
MARGIN = 0.15


def decode(data):
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Invalid upload size")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            w, h = image.size
            if min(w, h) < 32 or max(w, h) > 4096 or w * h > 8_000_000:
                raise ValueError("Unsupported image dimensions")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated images are unsupported")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG or PNG") from exc


def architecture():
    import timm
    return timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False, num_classes=3)


def preprocess():
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
    return Compose([Resize(256, interpolation=InterpolationMode.BICUBIC), CenterCrop(224), ToTensor(),
                    Normalize((.485, .456, .406), (.229, .224, .225))])


@lru_cache(maxsize=1)
def load_model():
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(LOCAL / "tomato.safetensors", framework="pt", device="cpu") as artifact:
            metadata = artifact.metadata() or {}
            if metadata.get("format") != "1" or json.loads(metadata.get("classes", "null")) != list(CLASSES):
                raise ValueError("Incompatible tomato checkpoint")
            weights = {name: artifact.get_tensor(name) for name in artifact.keys()}
    except SafetensorError as exc:
        raise ValueError("Invalid tomato checkpoint") from exc
    model = architecture()
    model.load_state_dict(weights)
    return model.eval()


def classify(image):
    import torch

    model = load_model()
    with torch.inference_mode():
        scores = model(preprocess()(image).unsqueeze(0)).softmax(1)[0].tolist()
    ranked = sorted(zip(CLASSES, scores), key=lambda item: -item[1])
    uncertain = ranked[0][1] < THRESHOLD or ranked[0][1] - ranked[1][1] < MARGIN
    return {"status": "uncertain" if uncertain else "candidate",
            "candidate": None if uncertain else ranked[0][0],
            "scores": dict(ranked)}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Classify one local tomato leaf JPEG or PNG")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    with args.image.open("rb") as stream:
        image = decode(stream.read(MAX_BYTES + 1))
    print(json.dumps(classify(image), indent=2))
