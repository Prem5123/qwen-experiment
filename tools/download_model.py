#!/usr/bin/env python3
"""Parallel, resumable downloader for the Qwen4-35B-A3B GGUF weights (stdlib only).

Usage: python3 tools/download_model.py [--dest models] [--conns 12] [--quant UD-Q6_K_XL]

Downloads from the unsloth/Qwen4-35B-A3B-GGUF repository on Hugging Face:
  <quant>/Qwen4-35B-A3B-<quant>-00001-of-00002.gguf   main model (+ MTP block)
  <quant>/Qwen4-35B-A3B-<quant>-00002-of-00002.gguf   n-gram (PLE) table
and verifies each file against the SHA-256 published by the Hub.
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request, urllib.error

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
UA = "qwen4-engine-downloader/1.0"
CHUNK = 64 << 20


def http(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def repo_files(subdir):
    with http(f"https://huggingface.co/api/models/{REPO}/tree/main/{subdir}") as r:
        return {e["path"]: e for e in json.load(r) if e.get("type") == "file"}


class Download:
    def __init__(self, url, path, size, conns):
        self.url, self.path, self.size, self.conns = url, path, size, conns
        self.state_path = path + ".chunks"
        self.nchunks = (size + CHUNK - 1) // CHUNK
        self.done = set()
        if os.path.exists(self.state_path) and os.path.exists(path):
            with open(self.state_path) as f:
                self.done = {int(x) for x in f.read().split()}
        self.lock = threading.Lock()
        self.bytes_now = 0
        self.failed = False
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        self.fd = fd
        self.todo = [i for i in range(self.nchunks) if i not in self.done]

    def worker(self):
        while True:
            with self.lock:
                if not self.todo or self.failed:
                    return
                i = self.todo.pop(0)
            start = i * CHUNK
            end = min(self.size, start + CHUNK) - 1
            for attempt in range(12):
                try:
                    got = 0
                    with http(self.url, {"Range": f"bytes={start}-{end}"}, timeout=90) as r:
                        if r.status != 206:
                            raise IOError(f"expected 206, got {r.status}")
                        while True:
                            buf = r.read(1 << 20)
                            if not buf:
                                break
                            os.pwrite(self.fd, buf, start + got)
                            got += len(buf)
                            with self.lock:
                                self.bytes_now += len(buf)
                    if got != end - start + 1:
                        raise IOError(f"short read {got} != {end - start + 1}")
                    with self.lock:
                        self.done.add(i)
                        with open(self.state_path, "a") as f:
                            f.write(f"{i}\n")
                    break
                except Exception as e:  # noqa: BLE001 - retry on any transport error
                    with self.lock:
                        self.bytes_now -= got
                    time.sleep(min(30, 2 ** attempt))
                    last = e
            else:
                print(f"\nchunk {i} failed permanently: {last}", file=sys.stderr)
                self.failed = True
                return

    def run(self):
        if not self.todo:
            return True
        threads = [threading.Thread(target=self.worker, daemon=True) for _ in range(self.conns)]
        for t in threads:
            t.start()
        base = len(self.done) * CHUNK
        t0 = time.time()
        last_print = 0
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            now = time.time()
            if now - last_print >= 15:
                last_print = now
                have = min(self.size, base + self.bytes_now)
                rate = self.bytes_now / max(1e-9, now - t0)
                eta = (self.size - have) / max(1.0, rate)
                print(f"  {os.path.basename(self.path)}: {have / 1e9:6.2f}/{self.size / 1e9:.2f} GB "
                      f"{rate / 1e6:6.1f} MB/s  ETA {eta / 60:5.1f} min", flush=True)
        os.close(self.fd)
        return not self.failed and len(self.done) == self.nchunks


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="models")
    ap.add_argument("--conns", type=int, default=12)
    ap.add_argument("--quant", default="UD-Q6_K_XL")
    ap.add_argument("--extra", action="append", default=[], help="extra repo-relative files (e.g. mmproj-F16.gguf)")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    files = repo_files(a.quant)
    if a.extra:
        root = repo_files("")
        for x in a.extra:
            if x not in root:
                sys.exit(f"{x} not found in repo root")
            files[x] = root[x]
    ok = True
    for rel, meta in sorted(files.items()):
        if not rel.endswith(".gguf"):
            continue
        size = meta["size"]
        want = (meta.get("lfs") or {}).get("oid")
        path = os.path.join(a.dest, os.path.basename(rel))
        stamp = path + ".sha256.ok"
        if os.path.exists(stamp) and os.path.getsize(path) == size:
            print(f"{path}: already downloaded and verified")
            continue
        print(f"{rel}: {size / 1e9:.2f} GB -> {path}", flush=True)
        d = Download(f"https://huggingface.co/{REPO}/resolve/main/{rel}", path, size, a.conns)
        if not d.run():
            print(f"{path}: download incomplete, re-run to resume", file=sys.stderr)
            ok = False
            continue
        if want and not a.no_verify:
            print(f"  verifying sha256 of {path} ...", flush=True)
            got = sha256_file(path)
            if got != want:
                print(f"  SHA-256 MISMATCH for {path}: {got} != {want}", file=sys.stderr)
                ok = False
                continue
            print("  sha256 OK", flush=True)
        with open(stamp, "w") as f:
            f.write((want or "unverified") + "\n")
        if os.path.exists(d.state_path):
            os.remove(d.state_path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
