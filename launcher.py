from __future__ import annotations
import argparse, os, shutil, subprocess, sys, time, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "launch_log.txt"
REQ = ROOT / "requirements.txt"
APP = ROOT / "app.py"

def env_root():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or os.environ.get("TMP")
    return (Path(base) / "BKTApps" / "TEv7") if base else (ROOT / ".bkt_env")

ENV_ROOT = env_root(); VENV = ENV_ROOT / "venv"; VENV_PY = VENV / "Scripts" / "python.exe"; MARKER = ENV_ROOT / "base_python.txt"

def log(msg):
    with LOG.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

def run_logged(cmd, label):
    log("> " + subprocess.list2cmdline(cmd))
    with LOG.open("a", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, text=True, shell=False)
    if p.returncode != 0: raise RuntimeError(f"{label} (codice {p.returncode})")

def works(exe):
    try:
        return Path(exe).exists() and subprocess.run([str(exe), "-c", "import sys;print(sys.executable)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except Exception: return False

def base_key():
    try: return str(Path(sys.executable).resolve()).lower()
    except Exception: return str(sys.executable).lower()

def ensure_env(reset=False):
    ENV_ROOT.parent.mkdir(parents=True, exist_ok=True)
    if reset and ENV_ROOT.exists(): shutil.rmtree(ENV_ROOT, ignore_errors=True)
    stale = VENV.exists() and (not works(VENV_PY) or not MARKER.exists() or MARKER.read_text(encoding="utf-8", errors="ignore").strip().lower() != base_key())
    if stale: shutil.rmtree(ENV_ROOT, ignore_errors=True)
    if not works(VENV_PY):
        ENV_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"Creo ambiente Python in percorso corto: {VENV}")
        run_logged([sys.executable, "-m", "venv", str(VENV)], "Creazione ambiente non riuscita")
        MARKER.write_text(base_key(), encoding="utf-8")

def imports_ok():
    try:
        p = subprocess.run([str(VENV_PY), "-c", "import streamlit,pandas,numpy,scipy,sklearn,openpyxl,xlrd; import engine"], cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        return p.returncode == 0
    except Exception: return False

def ensure_packages():
    if imports_ok(): print("Librerie: OK"); return
    print("Primo avvio: installo le librerie. Puo' richiedere alcuni minuti...")
    run_logged([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], "Aggiornamento pip non riuscito")
    run_logged([str(VENV_PY), "-m", "pip", "install", "--prefer-binary", "-r", str(REQ)], "Installazione librerie non riuscita")
    if not imports_ok(): raise RuntimeError("Test librerie fallito dopo installazione.")

def main():
    ap=argparse.ArgumentParser(add_help=False); ap.add_argument("--reset", action="store_true"); args,_=ap.parse_known_args()
    LOG.write_text("BKT Thematic v7\n", encoding="utf-8")
    try:
        if sys.version_info < (3,11): raise RuntimeError("Serve Python 3.11 o superiore.")
        if not APP.exists() or not REQ.exists(): raise RuntimeError("File mancanti: estrai nuovamente tutto lo ZIP.")
        print(f"Python: {sys.executable}")
        ensure_env(args.reset); ensure_packages()
        print("Avvio Streamlit... NON chiudere questa finestra mentre usi l'app.")
        import threading
        threading.Timer(3.0, lambda: webbrowser.open("http://localhost:8501")).start()
        cmd=[str(VENV_PY),"-m","streamlit","run",str(APP),"--server.address","localhost","--server.port","8501","--server.headless","false","--browser.gatherUsageStats","false"]
        return subprocess.run(cmd,cwd=str(ROOT),shell=False).returncode
    except Exception as e:
        log("ERRORE: "+repr(e)); print("\nERRORE:",e); print("Log:",LOG); input("Premi INVIO dopo aver fotografato/coperto l'errore..."); return 1

if __name__ == "__main__": raise SystemExit(main())
