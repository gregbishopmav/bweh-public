# Makes this folder a self-contained, portable app: double-click "Bweh.exe". No installer, no web server, no browser.
#
#   powershell -ExecutionPolicy Bypass -File build_gui.ps1                 (in place, ~10 min the first time, ~6 GB)
#   ... -Dest D:\Share [-Zip]                                              (a copy to give away: D:\Share\Bweh [+ Bweh.zip])
#
# In place (default) this folder IS the app: src\ runs directly (code changes need no rebuild), output\ work\
# results\ are the real data. The build only adds what isn't in git:
#   Bweh.exe     launcher (build\launcher.cs, compiled with the C# compiler that ships with Windows); it finds
#                runtime\ and src\ next to itself, so the folder can be renamed or moved freely
#   tennis.ico   its icon (build\make_icon.py)
#   runtime\     a full copy of this PC's Python 3.12 with every package the pipeline uses plus PySide6 (Qt)
#   ffmpeg\      ffmpeg.exe / ffprobe.exe (+ licence)
# With -Dest: runs src\share_build.py (the same as the app's File > "Make a copy to share..."): this app's runtime\,
# ffmpeg\, Bweh.exe, the src modules the app runs, the user docs and the model files a new match needs, then the
# personal-info check. The one copy list lives in share_build.py. The in-place build must exist first.
param(
    [string]$Dest = $PSScriptRoot,
    [switch]$Zip               # with -Dest: also make Bweh.zip next to the copy
)
$ErrorActionPreference = "Stop"
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
$repo = $PSScriptRoot
$sw = [Diagnostics.Stopwatch]::StartNew()
function Step($t) { Write-Host ("[{0,5:n0} s] {1}" -f $sw.Elapsed.TotalSeconds, $t) }
function Copy-Tree($from, $to, [string[]]$extra) {
    # robocopy: exit codes 0-7 are success (8+ = failure)
    $a = @($from, $to, "/MIR", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1", "/W:1") + $extra
    & robocopy @a | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy $from -> $to failed (code $LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force $Dest | Out-Null
$inPlace = (Resolve-Path $Dest).Path.TrimEnd([char]92) -eq (Resolve-Path $repo).Path.TrimEnd([char]92)
if (-not $inPlace) {
    $rt = Join-Path $repo "runtime\python.exe"
    if (-not (Test-Path $rt)) { throw "build the app in place first (run build_gui.ps1 without -Dest)" }
    Step "making a copy to share in $Dest (src\share_build.py)"
    $a = @("-u", (Join-Path $repo "src\share_build.py"), $Dest)
    if ($Zip) { $a += "--zip" }
    & $rt @a
    if ($LASTEXITCODE -ne 0) { throw "share_build.py failed (see above)" }
    Step "done"
    exit 0
}

if ($inPlace) {
    $rt = Join-Path $Dest "runtime\python.exe"
    if (-not (Test-Path $rt)) {
        # 1. Python runtime: copy the installed interpreter + its packages (relocatable on Windows; launcher scripts in
        #    Scripts\ keep old paths but are never used: everything runs as python -m / python script.py)
        $pyExe = (Get-Command python -ErrorAction Stop).Source
        $base = (& $pyExe -c "import sys; print(sys.base_prefix)").Trim()
        Step "copying Python from $base (several gigabytes, first time ~5-10 min)"
        Copy-Tree $base (Join-Path $Dest "runtime") @("/XD", "__pycache__")
        # 2. Qt for Python into the runtime's own site-packages (never the user's)
        Step "installing PySide6 (Qt) into the runtime"
        $env:PYTHONNOUSERSITE = "1"
        & $rt -m pip install --no-user --disable-pip-version-check --no-warn-script-location -q `
            "PySide6-Essentials==6.12.0" "PySide6-Addons==6.12.0"
        if ($LASTEXITCODE -ne 0) { throw "pip install PySide6 failed" }
        Remove-Item Env:\PYTHONNOUSERSITE
    }
    else { Step "runtime\ already there (delete it to copy Python again)" }
    $env:PYTHONNOUSERSITE = "1"
    & $rt -c "import PySide6, torch, cv2, sklearn, ultralytics; from PySide6 import QtMultimedia; print('runtime ok: PySide6', PySide6.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "the runtime cannot import the pipeline packages" }
    Remove-Item Env:\PYTHONNOUSERSITE

    # 3. FFmpeg (the build on PATH, e.g. winget Gyan.FFmpeg) + its licence
    if (-not (Test-Path (Join-Path $Dest "ffmpeg\bin\ffmpeg.exe"))) {
        $ff = (Get-Command ffmpeg -ErrorAction Stop).Source
        $ffbin = Split-Path $ff
        Step "copying FFmpeg from $ffbin"
        Copy-Tree $ffbin (Join-Path $Dest "ffmpeg\bin") @()
        $lic = Get-ChildItem (Split-Path $ffbin) -Filter "LICENSE*" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($lic) { Copy-Item $lic.FullName (Join-Path $Dest "ffmpeg\LICENSE.txt") -Force }
    }

    # 4. icon + launcher exe
    Step "building the launcher"
    & $rt (Join-Path $repo "build\make_icon.py") (Join-Path $Dest "tennis.ico") | Out-Null
    $csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if (-not (Test-Path $csc)) { throw "C# compiler not found at $csc (part of Windows' .NET Framework 4)" }
    & $csc /nologo /target:winexe /optimize "/win32icon:$(Join-Path $Dest 'tennis.ico')" /r:System.Windows.Forms.dll `
        "/out:$(Join-Path $Dest 'Bweh.exe')" (Join-Path $repo "build\launcher.cs")
    if ($LASTEXITCODE -ne 0) { throw "launcher compile failed" }
}

$gb = [math]::Round(((@("runtime", "ffmpeg") | ForEach-Object { Join-Path $Dest $_ } | Where-Object { Test-Path $_ } |
            ForEach-Object { Get-ChildItem $_ -Recurse -File -Force -ErrorAction SilentlyContinue } |
            Measure-Object Length -Sum).Sum) / 1GB, 1)
Step "done: $Dest (runtime + ffmpeg: $($gb) GB). Start it with Bweh.exe"
