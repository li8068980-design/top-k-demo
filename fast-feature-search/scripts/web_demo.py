"""Offline presentation UI for the C++ Top-K retrieval engine."""
import argparse
import csv
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from verify import check_rules, load_results

SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS = ("medium_10k", "large_100k")
ALGOS = ("v1", "v2", "v3", "v4_fast")
EXAMPLE = {
    "R06": ["z"],
    "R08": ["a", "c"],
    "R04": ["b", "c"],
    "R02": ["a", "b", "b"],
    "R01": ["a"],
}
EXAMPLE_QUERY = ["a", "a", "b", "x"]


class EngineError(RuntimeError):
    pass


class V4Worker:
    """A single indexed C++ process. Serialize requests through its pipes."""

    def __init__(self, engine, db, cwd):
        self.command = [str(engine), "--serve-v4", "--db", str(db)]
        self.cwd = cwd
        self.lock = threading.Lock()
        self.process = None
        self.lines = None
        self.metadata = None

    @staticmethod
    def collect(stdout, lines):
        try:
            for line in stdout:
                lines.put(line.rstrip("\r\n"))
        finally:
            lines.put(None)

    def receive(self, timeout):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty as error:
            raise EngineError("C++ 引擎响应超时，请重试。") from error
        if line is None:
            raise EngineError("C++ 引擎已退出。请确认使用了支持 --serve-v4 的新版程序。")
        return line.split("\t")

    def start_locked(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.stop_locked()
        self.process = subprocess.Popen(
            self.command, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, encoding="utf-8", bufsize=1,
        )
        self.lines = queue.Queue()
        threading.Thread(
            target=self.collect, args=(self.process.stdout, self.lines), daemon=True
        ).start()
        ready = self.receive(timeout=45)
        if len(ready) != 7 or ready[0] != "READY":
            raise EngineError("C++ 引擎未返回索引就绪信息。")
        self.metadata = {
            "refs": int(ready[1]), "vocabulary": int(ready[2]), "postings": int(ready[3]),
            "io_ms": float(ready[4]), "prep_ms": float(ready[5]), "index_mib": float(ready[6]),
        }

    def stop_locked(self):
        process = self.process
        self.process = None
        self.metadata = None
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdin.close()
            process.stdout.close()

    def close(self):
        with self.lock:
            self.stop_locked()

    def warm(self):
        with self.lock:
            try:
                self.start_locked()
            except (EngineError, OSError, ValueError):
                self.stop_locked()
                raise

    def search(self, tokens, k):
        with self.lock:
            try:
                self.start_locked()
                self.process.stdin.write("\t".join([str(k), *tokens]) + "\n")
                self.process.stdin.flush()
                header = self.receive(timeout=10)
                if len(header) < 5 or header[0] != "RESULT":
                    raise EngineError("C++ 引擎返回了无法识别的结果。")
                hits = []
                for rank in range(1, int(header[4]) + 1):
                    ref_id, score, *common = self.receive(timeout=10)
                    hits.append({"rank": rank, "ref_id": ref_id, "score": int(score), "common": common})
                unique = list(dict.fromkeys(tokens))
                known = set(header[5:])
                return {
                    "hits": hits, "query_us": float(header[1]), "postings": int(header[2]),
                    "candidates": int(header[3]), "entered": len(tokens), "unique": len(unique),
                    "unknown": [token for token in unique if token not in known],
                }
            except (EngineError, OSError, ValueError):
                self.stop_locked()
                raise


class Demo:
    def __init__(self, root, engine, scratch):
        self.root, self.engine, self.scratch = root, engine, scratch
        self.recheck_lock = threading.Lock()
        small = scratch / "example.tsv"
        with small.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("ref_id\tfeatures\n")
            for ref_id, features in EXAMPLE.items():
                handle.write(f"{ref_id}\t{','.join(features)}\n")
        self.example = V4Worker(engine, small, root)
        self.live = V4Worker(engine, self.data_path("large_100k", "reference.tsv"), root)
        self.startup_error = None

    @staticmethod
    def data_path(dataset, file):
        return Path("student_data", "01_search", dataset, file)

    def warm(self):
        try:
            self.live.warm()
        except (OSError, ValueError, EngineError) as error:
            self.startup_error = str(error)
            print(f"索引预热失败：{error}", flush=True)

    def close(self):
        self.live.close()
        self.example.close()

    def presets(self):
        path = self.root / self.data_path("large_100k", "queries.tsv")
        with path.open(encoding="utf-8") as handle:
            next(handle)
            return [
                {"id": query_id, "features": features}
                for query_id, features in (next(handle).rstrip("\r\n").split("\t", 1) for _ in range(2))
            ]

    def saved_result(self, dataset, algo):
        results = self.root / "results"
        names = [f"{dataset}_{algo}.tsv"]
        if algo == "v4_fast":
            prefix = "l" if dataset == "large_100k" else "m"
            names.extend([f"{prefix}_v4_fast.tsv", f"{prefix}_v4.tsv", f"web_race_{dataset}_{algo}.tsv"])
        return next((results / name for name in names if (results / name).is_file()), None)

    def verification(self, paths, k=4, preview_size=0):
        rows = {algo: load_results(path) for algo, path in paths.items() if path is not None}
        baseline = rows.get("v1")
        if not baseline:
            return None
        comparisons = {}
        for algo, values in rows.items():
            try:
                check_rules(values, k)
                comparisons[algo] = values == baseline
            except AssertionError:
                comparisons[algo] = False
        report = {"rows": len(baseline), "comparisons": comparisons}
        if preview_size:
            report["preview"] = {algo: values[:preview_size] for algo, values in rows.items()}
        return report

    def benchmark(self, dataset):
        file = self.root / "results" / "benchmark_summary.csv"
        with file.open(encoding="utf-8", newline="") as handle:
            rows = [
                {key: value if key in ("dataset", "algo") else float(value) for key, value in row.items()}
                for row in csv.DictReader(handle) if row["dataset"] == dataset and row["algo"] in ALGOS
            ]
        paths = {algo: self.saved_result(dataset, algo) for algo in ALGOS}
        return {"rows": rows, "verification": self.verification(paths)}

    def run_batch(self, dataset, algo, output):
        proc = subprocess.run(
            [str(self.engine), "--db", str(self.data_path(dataset, "reference.tsv")),
             "--query", str(self.data_path(dataset, "queries.tsv")), "--k", "4",
             "--algo", algo, "--out", str(output)],
            cwd=self.root, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        )
        if proc.returncode or not proc.stderr.strip():
            raise EngineError(f"{algo} 批量运行失败，请检查数据及引擎。")
        return json.loads(proc.stderr.strip().splitlines()[-1])

    def recheck(self, dataset):
        baseline = self.saved_result(dataset, "v1")
        if baseline is None:
            raise EngineError("缺少 V1 基准输出，无法复核。")
        with self.recheck_lock, tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            paths = {"v1": baseline}
            rows = []
            for algo in ("v3", "v4_fast"):
                paths[algo] = Path(tmp) / f"{algo}.tsv"
                rows.append(self.run_batch(dataset, algo, paths[algo]))
            return {"rows": rows, "verification": self.verification(paths, preview_size=10)}


class Handler(BaseHTTPRequestHandler):
    server_version = "TopKDemo"

    def log_message(self, pattern, *args):
        if args and isinstance(args[0], str) and " /api/" in args[0]:
            super().log_message(pattern, *args)

    def send_body(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def send_json(self, payload, status=200):
        self.send_body(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", status)

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError
            return payload
        except (ValueError, UnicodeError) as error:
            raise ValueError("请求格式有误或内容过长。") from error

    def dispatch(self, method):
        path = urlsplit(self.path).path
        demo = self.server.demo
        try:
            assets = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                      "/app.js": ("app.js", "text/javascript")}
            if method == "GET" and path in assets:
                name, mime = assets[path]
                self.send_body((SCRIPT_DIR.parent / "web" / name).read_bytes(), mime + "; charset=utf-8")
                return
            if method == "GET" and path == "/api/status":
                result = {"index": demo.live.metadata, "error": demo.startup_error}
            elif method == "GET" and path == "/api/presets":
                result = demo.presets()
            elif method == "POST" and path in ("/api/example", "/api/search"):
                payload = self.read_json()
                k = payload.get("k", 4)
                if type(k) is not int or not 1 <= k <= 20:
                    raise ValueError("K 必须是 1 到 20 之间的整数。")
                if path == "/api/example":
                    query = payload.get("query", EXAMPLE_QUERY)
                    if not isinstance(query, list) or not 1 <= len(query) <= 4 or any(
                            token not in EXAMPLE_QUERY for token in query):
                        raise ValueError("请选择示例特征。")
                    result = demo.example.search(query, k)
                    result.update({"refs": EXAMPLE, "query": query})
                else:
                    features = payload.get("features", "")
                    if not isinstance(features, str) or "\x00" in features:
                        raise ValueError("请输入有效的特征文本。")
                    tokens = [item for item in re.split(r"[,，;；\s]+", features.strip()) if item]
                    if not tokens or len(tokens) > 2000:
                        raise ValueError("请输入 1 到 2,000 个特征。")
                    result = demo.live.search(tokens, k)
                    result["index"] = demo.live.metadata
            elif method == "POST" and path in ("/api/benchmark", "/api/recheck"):
                dataset = self.read_json().get("dataset")
                if dataset not in DATASETS:
                    raise ValueError("请选择有效的数据集。")
                result = demo.benchmark(dataset) if path == "/api/benchmark" else demo.recheck(dataset)
            else:
                self.send_json({"error": "页面或接口不存在。"}, 404)
                return
            self.send_json(result)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except (OSError, EngineError, subprocess.TimeoutExpired, AssertionError, StopIteration, KeyError) as error:
            self.send_json({"error": f"操作未完成。{error}"}, 503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=SCRIPT_DIR.parent)
    parser.add_argument("--engine", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    exe_name = "search_engine.exe" if os.name == "nt" else "search_engine"
    engine = args.engine.resolve() if args.engine else SCRIPT_DIR.parent / exe_name
    if not engine.is_file():
        parser.error(f"找不到新版引擎：{engine}")
    if not (root / Demo.data_path("large_100k", "reference.tsv")).is_file():
        parser.error(f"找不到课程数据，请检查 --project-root：{root}")

    with tempfile.TemporaryDirectory(prefix="topk-demo-") as tmp:
        demo = Demo(root, engine, Path(tmp))
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.demo = demo
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"Top-K 检索演示已启动：{url}", flush=True)
            threading.Thread(target=demo.warm, daemon=True).start()
            if not args.no_open:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                demo.close()


if __name__ == "__main__":
    main()
