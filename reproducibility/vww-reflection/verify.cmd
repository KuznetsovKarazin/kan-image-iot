@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe verify.py
if errorlevel 1 goto failed
echo Verification completed.
pause
exit /b 0
:failed
echo Verification failed. See the messages above.
pause
exit /b 1
