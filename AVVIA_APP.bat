@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title BKT SAT Thematic Equity - Avvio v7
set "CHECKFILE=%TEMP%\bkt_python_%RANDOM%_%RANDOM%.txt"
set "PYMODE="
echo.
echo ============================================================
echo  BKT SAT THEMATIC EQUITY - DYNAMIC 70-30 v7
echo ============================================================
echo Cerco Python 3.11 o superiore...
py -c "import sys;print('OK' if sys.version_info >= (3,11) else 'OLD')" > "%CHECKFILE%" 2>&1
findstr /C:"OK" "%CHECKFILE%" >nul 2>&1 && set "PYMODE=PY" && goto FOUND
python -c "import sys;print('OK' if sys.version_info >= (3,11) else 'OLD')" > "%CHECKFILE%" 2>&1
findstr /C:"OK" "%CHECKFILE%" >nul 2>&1 && set "PYMODE=PYTHON" && goto FOUND
python3 -c "import sys;print('OK' if sys.version_info >= (3,11) else 'OLD')" > "%CHECKFILE%" 2>&1
findstr /C:"OK" "%CHECKFILE%" >nul 2>&1 && set "PYMODE=PYTHON3" && goto FOUND
echo ERRORE: Python 3.11 o superiore non trovato.
type "%CHECKFILE%"
del "%CHECKFILE%" >nul 2>&1
pause
exit /b 1
:FOUND
del "%CHECKFILE%" >nul 2>&1
if /I "%PYMODE%"=="PY" py "%~dp0launcher.py" %*
if /I "%PYMODE%"=="PYTHON" python "%~dp0launcher.py" %*
if /I "%PYMODE%"=="PYTHON3" python3 "%~dp0launcher.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
