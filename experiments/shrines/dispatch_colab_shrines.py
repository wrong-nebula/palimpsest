"""Dispatch and sync the Shrine & Temple (`⛩` + `卍` + `datalab-to/surya-ocr-2.5` + `0.5m LiDAR`) pipeline on idle Colab Worker 2."""
from __future__ import annotations

import base64
import io
import json
import logging
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests
from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

logging.disable(logging.CRITICAL)

ROOT = Path(__file__).resolve().parents[2]
SHR = ROOT / "experiments/shrines"
TARGET_ENDPOINT = "m-s-use4a5-1tnp63k2mhr2j"


def get_worker2():
    assignments = state.client.list_assignments()
    for a in assignments:
        if a.endpoint == TARGET_ENDPOINT:
            return a
    raise RuntimeError(f"Endpoint {TARGET_ENDPOINT} not found in {[a.endpoint for a in assignments]}")


def build_payload() -> str:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT / "palimpsest").glob("*.py"):
            z.write(p, f"palimpsest/{p.name}")
        for name in (
            "kokudo_tiles.py",
            "lidar_morphology.py",
            "surya_map_ocr.py",
            "colab_verify_11_sites.py",
            "colab_historical_maps.py",
            "colab_lidar_shrine_bench.py",
            "modern_gsi_osm_catalog.json",
        ):
            z.write(SHR / name, name)
        leads = ROOT / "data/output/colab_100km2/leads.geojson"
        if leads.exists():
            z.write(leads, "leads.geojson")
        runner = """import os, subprocess, sys, time
from pathlib import Path

root = Path('/content/palim-shrines')
log = root / 'run.log'

def run_step(name, script):
    t0 = time.time()
    print(f'>>> START {name} ({script})', flush=True)
    r = subprocess.run([sys.executable, script], cwd=root)
    dt = time.time() - t0
    print(f'<<< END {name} rc={r.returncode} elapsed={dt:.1f}s', flush=True)
    if r.returncode != 0:
        raise SystemExit(r.returncode)

# Install surya-ocr + transformers for datalab-to/surya-ocr-2.5 historical map CJK OCR
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-q', 'surya-ocr>=0.23.0', 'transformers>=5.0.0', 'accelerate'], cwd=root)

run_step('verify_11_sites', 'colab_verify_11_sites.py')
run_step('historical_maps_100km2', 'colab_historical_maps.py')
run_step('lidar_shrine_benchmark', 'colab_lidar_shrine_bench.py')
(root / 'DONE.ok').write_text('ok\\n')
print('ALL SHRINE STEPS COMPLETE', flush=True)
"""
        z.writestr("run_all.py", runner)
    return base64.b64encode(mem.getvalue()).decode()


def launch():
    a = get_worker2()
    payload = build_payload()
    rt = ColabRuntime(a.runtime_proxy_info.url, a.runtime_proxy_info.token)
    code = f"""
import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

root = Path('/content/palim-shrines')
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as z:
    z.extractall(root)

# Reuse CSF/laspy/rasterio/pyproj already installed in /content/palim100-survey-v1-2/packages!
pkg = Path('/content/palim100-survey-v1-2/packages')
env = dict(
    os.environ,
    OMP_NUM_THREADS='2',
    OPENBLAS_NUM_THREADS='2',
    PYTHONPATH=(str(pkg) + os.pathsep if pkg.exists() else '') + str(root),
    PYTHONUNBUFFERED='1',
)
log = root / 'run.log'
with log.open('wb') as out:
    proc = subprocess.Popen([sys.executable, str(root / 'run_all.py')], cwd=root, env=env, stdout=out, stderr=out, start_new_session=True)
(root / 'running.pid').write_text(str(proc.pid))
print('LAUNCHED_PID', proc.pid, 'FREE_GB', round(shutil.disk_usage('/content').free / 1e9, 1))
"""
    try:
        outs = rt.execute_code(code, timeout=120)
        for o in outs:
            if o.get("output_type") == "error":
                raise RuntimeError(f"{o.get('ename')} {o.get('evalue')}")
        print("".join(o.get("text", "") for o in outs).strip())
    finally:
        if rt.kernel_id:
            rt.stop(shutdown_kernel=True)


def pull_artifacts():
    a = get_worker2()
    base = a.runtime_proxy_info.url.rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": a.runtime_proxy_info.token}
    sess = requests.Session()
    r = sess.get(f"{base}/api/contents/{quote('content/palim-shrines', safe='/')}", params=params, timeout=30)
    if r.status_code == 404:
        print("Remote directory not found yet.")
        return
    r.raise_for_status()
    names = {it["name"] for it in r.json().get("content", [])}
    print("Remote files:", sorted(names))
    want = [
        "run.log",
        "DONE.ok",
        "user_11_sites_report.json",
        "user_11_sites_sheet.png",
        "haison_shrines_sheet.png",
        "historical_kyuhanzu_catalog.json",
        "vanished_candidates_sheet.png",
        "lidar_shrine_benchmark.json",
        "lidar_shrine_discoveries_sheet.png",
    ]
    out_dir = SHR / "colab_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in want:
        if fn not in names:
            continue
        fr = sess.get(f"{base}/api/contents/{quote('content/palim-shrines/' + fn, safe='/')}", params={**params, "content": "1"}, timeout=60)
        fr.raise_for_status()
        item = fr.json()
        raw = base64.b64decode(item["content"]) if item.get("format") == "base64" else item["content"].encode()
        (out_dir / fn).write_bytes(raw)
        print(f"  Pulled {fn} ({len(raw)} bytes)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "launch":
        launch()
    elif cmd == "pull":
        pull_artifacts()
