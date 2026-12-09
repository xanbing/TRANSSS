@echo off
setlocal DisableDelayedExpansion
title TRANSSS
pushd "%~dp0"
if errorlevel 1 goto folder_error

set "APP_PYTHON=.venv\Scripts\python.exe"
set "PYTHON_CHECK=import sys, sysconfig; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 12) and sysconfig.get_platform() == 'win-amd64'))"
if exist "%APP_PYTHON%" goto check_environment

for %%V in (3.12 3.11 3.10) do (
    py -%%V -c "%PYTHON_CHECK%" >nul 2>&1
    if not errorlevel 1 (
        echo Creating the app environment...
        py -%%V -m venv .venv
        if errorlevel 1 goto setup_error
        goto check_environment
    )
)

python -c "%PYTHON_CHECK%" >nul 2>&1
if errorlevel 1 goto python_error
echo Creating the app environment...
python -m venv .venv
if errorlevel 1 goto setup_error

:check_environment
"%APP_PYTHON%" -c "%PYTHON_CHECK%" >nul 2>&1
if errorlevel 1 goto venv_error
if exist ".venv\requirements.installed.txt" (
    fc /b requirements.txt .venv\requirements.installed.txt >nul 2>&1
    if not errorlevel 1 (
        "%APP_PYTHON%" -c "import keyring, pyaudiowpatch, PySide6.QtWidgets, websocket, webrtcvad" >nul 2>&1
        if not errorlevel 1 goto launch
    )
)

echo Installing app dependencies. The first run may take a few minutes...
"%APP_PYTHON%" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto setup_error
copy /y requirements.txt .venv\requirements.installed.txt >nul
if errorlevel 1 goto setup_error

:launch
"%APP_PYTHON%" -m voice_overlay
if errorlevel 1 goto launch_error
popd
endlocal
exit /b 0

:python_error
echo Python 3.10, 3.11, or 3.12 ^(Windows x64^) is required.
echo Install Python 3.12 from https://www.python.org/downloads/windows/ and run start.cmd again.
goto error

:venv_error
echo The existing .venv could not start with a supported Python version.
echo Rename the .venv folder, then run start.cmd again to recreate it.
goto error

:setup_error
echo Dependency setup failed. Check the output above and your connection to PyPI.
goto error

:launch_error
echo The app stopped with an error. Check the output above for details.
goto error

:folder_error
echo The launcher could not open the app folder. Extract the zip before launching.
pause
exit /b 1

:error
popd
pause
exit /b 1
