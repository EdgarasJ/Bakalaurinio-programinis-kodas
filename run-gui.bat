@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHON_EXE=%ROOT%.portable-runtime\venv\Scripts\python.exe"
cd /d "%ROOT%"

if not exist "%PYTHON_EXE%" (
  echo Portable runtime was not found.
  echo Run bootstrap-portable.ps1 first.
  exit /b 1
)

"%PYTHON_EXE%" -m bakalaurinis_app.cli gui --settings "%ROOT%settings.toml"
