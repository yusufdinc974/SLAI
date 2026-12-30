"""Prepare the 1000/100 corpus and run the Colab-only Qwen service."""
import json
import os
import secrets
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "size_1000_overlap_100"
ARCHIVES = {
    "chunks": ("data.zip", "1osBUbfOkTkhB4SEdm_qECo2OskoV-yNE"),
    "embeddings": ("embeddings.zip", "1-r_IFhaNjpNF6kT1hQ7tm7xwDlgVwJLv"),
}


def extract_records(archive, dest, vectors):
    dest.mkdir(parents=True, exist_ok=True)
    ids = set()
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            path = Path(member.replace("\\", "/"))
            if path.parent.name != EXPERIMENT or path.suffix != ".json":
                continue
            raw = z.read(member)
            rows = json.loads(raw)
            if not isinstance(rows, list) or not rows or "passage_id" not in rows[0]:
                continue
            if ("embedding" in rows[0]) != vectors:
                continue
            for row in rows:
                key = row["passage_id"]
                if not key or key in ids:
                    raise ValueError(f"Invalid or duplicate passage ID in {member}")
                ids.add(key)
            (dest / path.name).write_bytes(raw)
    return ids


def prepare_data():
    import gdown
    from vectorstore.index_all_experiments import QdrantClient, index_experiment

    groups = {}
    for kind, (filename, file_id) in ARCHIVES.items():
        archive = ROOT.parent / filename
        if not zipfile.is_zipfile(archive):
            gdown.download(id=file_id, output=str(archive))
        if not zipfile.is_zipfile(archive):
            raise RuntimeError(f"Drive indirmesi başarısız: {filename}")
        groups[kind] = extract_records(archive, ROOT / "data" / kind / EXPERIMENT,
                                       kind == "embeddings")
    if len(groups["chunks"]) != 2267 or groups["chunks"] != groups["embeddings"]:
        raise ValueError("2.267 pasaj ve vektör eşleşmedi.")
    client = QdrantClient(path=str(ROOT / "data/qdrant"))
    try:
        name = "isg_" + EXPERIMENT
        if client.collection_exists(name) and client.count(name, exact=True).count != 2267:
            raise RuntimeError("Eksik indeks. Yeni bir Colab çalışma zamanında tekrar deneyin.")
        index_experiment(client, ROOT / "data/embeddings" / EXPERIMENT)
        if client.count(name, exact=True).count != 2267:
            raise RuntimeError("Qdrant indekslemesi tamamlanmadı.")
    finally:
        client.close()


def serve_model(generate):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.headers.get("Authorization") != token:
                return self.send_error(403)
            try:
                q, contexts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                body = json.dumps(generate(q, contexts)).encode()
            except Exception as error:
                return self.send_error(500, type(error).__name__)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict(os.environ, LOCAL_QWEN=f"http://127.0.0.1:{server.server_port}",
               LOCAL_SESSION=token, SLAI_GENERATOR_MODULE="colab_live", SLAI_LIVE="1")
    return server, env


def generate_answer(question, contexts):
    import requests
    response = requests.post(os.environ["LOCAL_QWEN"],
                             headers={"Authorization": os.environ["LOCAL_SESSION"]},
                             json=[question, contexts], timeout=180)
    response.raise_for_status()
    answer = response.json()
    if not answer.strip():
        raise RuntimeError("Qwen boş yanıt döndürdü.")
    return answer
