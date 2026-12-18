@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
if errorlevel 1 (
    echo VFXit Studio setup could not finish.
    pause
    exit /b 1
)
echo VFXit Studio is ready in your Start menu.
pause
