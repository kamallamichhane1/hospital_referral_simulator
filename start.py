"""Single start command:  python start.py
Starts the API (http://localhost:8000/docs) and the dashboard (http://localhost:8501) on a local SQLite file.
For PostgreSQL/PostGIS use:  docker compose up --build"""
import subprocess, sys, os, signal, time

env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.path.join(os.getcwd(), "prototype")]))
procs = [
    subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--app-dir", "prototype", "--port", "8000"], env=env),
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", "prototype/dashboard.py", "--server.port", "8501",
                      "--server.headless", "true"], env=env),
]
try:
    while all(p.poll() is None for p in procs):
        time.sleep(1)
finally:
    for p in procs:
        p.send_signal(signal.SIGTERM)
