"""Launcher de la Databricks App: arranca Streamlit en el puerto que exige la plataforma.

Databricks enruta al puerto de la variable DATABRICKS_APP_PORT (no siempre 8080),
por eso lo leemos en runtime en vez de hardcodearlo.
"""

import os
import subprocess
import sys

port = os.environ.get("DATABRICKS_APP_PORT", "8080")

subprocess.run(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        port,
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
    ],
    check=True,
)
