import subprocess, sys, time, zipfile
from pathlib import Path

MODELS = ["qwen3_4b_inst", "xlam2_3b", "hammer21_3b", "llama32_3b"]
t0 = time.time()
failures = []
for slug in MODELS:
    print(f"\n>>> P6 Day-1 Subprocess: {slug}", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "/content/run_p6_day1.py", slug],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        print(f"!!! {slug} FAILED RC={rc}", flush=True)
        failures.append((slug, rc))

res_dir = Path("/content/p6_day1/results")
zip_path = Path("/content/results_p6_day1.zip")
packed = []
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(res_dir.glob("*.json")):
        zf.write(p, arcname=p.name)
        packed.append(p.name)
        print(f"  packed {p.name} ({p.stat().st_size/1e6:.2f} MB)", flush=True)
print(f"\nP6 DAY-1 DONE in {(time.time()-t0)/60:.1f} min -> {zip_path} ({len(packed)} files) | failures={failures}", flush=True)
