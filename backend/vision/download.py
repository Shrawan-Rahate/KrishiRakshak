"""Fetch a deterministic color-only subset into private/vision."""
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

REV = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
REPO = "spMohanty/PlantVillage-Dataset"
TREES = {
    "Tomato___healthy": "570719429980b269e772b9782ce33d225ced66c8",
    "Tomato___Early_blight": "02df6aeaae1e244b176282be814c3e025e4c82d2",
    "Tomato___Late_blight": "8e1c2eabde01d6ddeb1943799d3c552d6e2a47a5",
}


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def main():
    root = Path("private/vision")
    rng = random.Random(42)
    jobs = []
    for folder, tree in TREES.items():
        entries = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{tree}"))["tree"]
        names = sorted(e["path"] for e in entries if e["path"].lower().endswith((".jpg", ".jpeg", ".png")))
        for name in rng.sample(names, 150):
            jobs.append((folder, name))

    def download(job):
        folder, name = job
        path = root / "images" / folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            src = f"https://raw.githubusercontent.com/{REPO}/{REV}/raw/color/{folder}/{quote(name)}"
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(fetch(src))
            temporary.replace(path)

    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(download, jobs), 1):
            if i % 50 == 0:
                print(i, flush=True)
    (root / "subset.json").write_text(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
