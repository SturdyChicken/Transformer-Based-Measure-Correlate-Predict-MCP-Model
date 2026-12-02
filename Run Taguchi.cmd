@echo off
setlocal
set "TAGUCHI_PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist "%TAGUCHI_PYTHON%" (
    "%TAGUCHI_PYTHON%" "%~dp0run_taguchi.py" %*
) else (
    python "%~dp0run_taguchi.py" %*
)
set "TAGUCHI_EXIT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %TAGUCHI_EXIT%
