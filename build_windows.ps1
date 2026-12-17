$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Create the environment first: py -3.12 -m venv .venv; .venv\Scripts\python.exe -m pip install -r dependancies.txt"
}
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --name orbital-sim `
  --add-data "solar_system_orbital_parameters.yaml;." main.py
