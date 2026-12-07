#!/usr/bin/env python3
"""
fetch_data.py — Download the dataset published as GitHub Release assets, verify sha256, unzip.

  python scripts/fetch_data.py                       # from the repo/tag in data/manifest.json
  python scripts/fetch_data.py --tag data-v2         # another release
  python scripts/fetch_data.py --local-dir ~/Downloads   # assets already downloaded manually
"""
import argparse, gzip, hashlib, json, os, shutil, sys, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    man_path = os.path.join(ROOT, "data", "manifest.json")
    man = json.load(open(man_path))
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=man["repo"]); ap.add_argument("--tag", default=man["release_tag"])
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    ap.add_argument("--local-dir", help="folder already containing the .gz assets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for asset in man["assets"]:
        gz = os.path.join(a.local_dir or a.out, asset["name"])
        if not os.path.exists(gz):
            url = f"https://github.com/{a.repo}/releases/download/{a.tag}/{asset['name']}"
            print(f"⬇️  {url}")
            urllib.request.urlretrieve(url, gz)
        if sha256(gz) != asset["sha256"]:
            sys.exit(f"❌ checksum mismatch for {asset['name']} — file corrupt or a different release")
        dest = os.path.join(a.out, asset["name"][:-3])
        with gzip.open(gz, "rb") as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"✅ {dest} ({asset['rows']} rows)")


if __name__ == "__main__":
    main()
