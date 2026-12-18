param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'VFXit Studio'),
    [string]$ModelSource,
    [switch]$NoShortcuts
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$source = $PSScriptRoot
$destination = [IO.Path]::GetFullPath($InstallDir)
if ([IO.Path]::GetFullPath($source).TrimEnd('\') -eq $destination.TrimEnd('\')) {
    throw 'Choose a different installation directory from the source directory.'
}

Write-Host "Installing VFXit Studio to $destination"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$files = @(
    'vfxit.py', 'person_tracker.py', 'background_model.py', 'frame_effects.py',
    'gaze_effect.py', 'global_hotkeys.py', 'camera_devices.py', 'studio.py',
    'requirements-live-background.txt', 'requirements-studio.txt',
    'requirements.txt', 'README.md'
)
foreach ($name in $files) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination (Join-Path $destination $name) -Force
}
Copy-Item -LiteralPath (Join-Path $source 'meme_effects') -Destination $destination -Recurse -Force

$python = Join-Path $destination '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv (Join-Path $destination '.venv')
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv (Join-Path $destination '.venv')
    } else {
        throw 'Install 64-bit Python 3.12 from python.org, then run the installer again.'
    }
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $python)) {
        throw 'Could not create the Python environment. Install 64-bit Python 3.12 and retry.'
    }
}
& $python -c "import struct, sys; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8, 'Requires 64-bit Python 3.12'"
if ($LASTEXITCODE -ne 0) { throw 'VFXit Studio requires 64-bit Python 3.12.' }
& $python -m pip install --disable-pip-version-check -r (Join-Path $destination 'requirements-studio.txt')
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed. Check the error above and rerun setup.' }

$models = Join-Path $destination 'models'
New-Item -ItemType Directory -Force -Path $models | Out-Null
$urls = @{
    'pose_landmarker_lite.task' = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
    'face_landmarker.task' = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'
    'hand_landmarker.task' = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
}
foreach ($name in $urls.Keys) {
    $target = Join-Path $models $name
    if (Test-Path -LiteralPath $target) { continue }
    $partial = "$target.partial"
    if ($ModelSource -and (Test-Path -LiteralPath (Join-Path $ModelSource $name))) {
        Copy-Item -LiteralPath (Join-Path $ModelSource $name) -Destination $partial -Force
    } else {
        Write-Host "Downloading $name"
        Invoke-WebRequest -Uri $urls[$name] -OutFile $partial
    }
    Move-Item -LiteralPath $partial -Destination $target -Force
}

if (!$NoShortcuts) {
    $programs = [Environment]::GetFolderPath('Programs')
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut((Join-Path $programs 'VFXit Studio.lnk'))
    $shortcut.TargetPath = Join-Path $destination '.venv\Scripts\pythonw.exe'
    $shortcut.Arguments = '"' + (Join-Path $destination 'studio.py') + '"'
    $shortcut.WorkingDirectory = $destination
    $shortcut.Description = 'Real-time AI webcam effects'
    $shortcut.Save()
}
Write-Host "Installation complete. Run: $python $(Join-Path $destination 'studio.py')"
