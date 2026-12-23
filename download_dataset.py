"""步驟一：下載資料集，整理成四類垃圾，每類預設 800 張。

來源：https://huggingface.co/datasets/omasteam/waste-garbage-management-dataset（MIT）
"""
import argparse
import json
import random
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from config import CLASS_NAMES, RAW_DIR, SEED, SOURCE_CLASSES
from image_utils import decode, dhash

REPO = "omasteam/waste-garbage-management-dataset"
REVISION = "e940ab395808a726648cfe6d122958469836d227"  # 固定版本，確保結果可重現
DUPLICATE_DISTANCE = 4  # dHash 相差不超過此位元數即視為重複


def fetch(url, retries=6):
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read(), response.headers
        except (urllib.error.URLError, TimeoutError) as error:
            permanent = isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404)
            if permanent or attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def list_files(source_class):
    """列出來源細類底下所有圖片路徑（自動翻頁）。"""
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{source_class}?limit=1000"
    paths = []
    while url:
        body, headers = fetch(url)
        paths += [item["path"] for item in json.loads(body) if item["type"] == "file"]
        link = headers.get("Link", "")
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
    return sorted(paths)


def download(path):
    return path, fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}")[0]


def is_duplicate(value, seen):
    return any((value ^ other).bit_count() <= DUPLICATE_DISTANCE for other in seen)


def collect(source_class, count, target, seen, pool):
    """隨機抽圖並下載，略過壞檔與重複圖片，直到湊滿 count 張。"""
    candidates = list_files(source_class)
    random.Random(f"{SEED}-{source_class}").shuffle(candidates)
    saved = 0
    while saved < count:
        batch, candidates = candidates[: count - saved], candidates[count - saved:]
        if not batch:
            raise RuntimeError(f"{source_class} 只有 {saved} 張可用圖片，不足 {count} 張")
        for path, data in pool.map(download, batch):
            image = decode(data)
            if image is None:
                continue
            value = dhash(image)
            if is_duplicate(value, seen):
                continue
            seen.append(value)
            (target / path.split("/")[-1]).write_bytes(data)
            saved += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=800, help="每一大類的圖片張數")
    args = parser.parse_args()

    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    seen = []
    with ThreadPoolExecutor(16) as pool:
        for name in CLASS_NAMES:
            target = RAW_DIR / name
            target.mkdir(parents=True)
            sources = SOURCE_CLASSES[name]
            for i, source in enumerate(sources):
                share = args.per_class // len(sources) + (i < args.per_class % len(sources))
                collect(source, share, target, seen, pool)
            print(f"{name}: {len(list(target.iterdir()))} 張")


if __name__ == "__main__":
    main()
