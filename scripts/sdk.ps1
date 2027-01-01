# Run in the developer shell to provision and activate the pinned x64 SDKs.
[CmdletBinding()]
param(
    [string]$Directory = (Join-Path $PSScriptRoot '..\build\sdk')
)
$ErrorActionPreference = 'Stop'
$root = (New-Item -ItemType Directory -Force -Path $Directory).FullName
$ff = 'ffmpeg-n9.1-70-g8012bd6348-win64-lgpl-shared-9.1'
$release = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-12-31-12-43'

function Get-SisuArchive([string]$Url, [string]$Digest) {
    $file = Join-Path $root ($Url.Split('/')[-1])
    if (!(Test-Path -LiteralPath $file)) {
        Invoke-WebRequest $Url -OutFile $file
    }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Digest) {
        throw "Unexpected SHA-256 for $file"
    }
    return $file
}

$ffmpeg = Get-SisuArchive "$release/$ff.zip" 'c673ee8c24b61fcbbd7dba23e7f18a30dd4087f995c728b647ad2e4f2faab6bb'
$opencv = Get-SisuArchive 'https://github.com/opencv/opencv/releases/download/5.1.0/opencv-5.1.0-windows.exe' '7f3365154dcc3543eb75855e9dd1e144e94c7f666be16ed2e563faa5d93b0b7b'
$tool = Get-Command 7z.exe -ErrorAction SilentlyContinue
$seven = if ($tool) { $tool.Source } else { Join-Path $env:ProgramFiles '7-Zip\7z.exe' }
if (!(Test-Path -LiteralPath $seven)) { throw 'Install 7-Zip or put 7z.exe on PATH.' }

$env:FFMPEG_ROOT = Join-Path $root $ff
$cv = Join-Path $root 'opencv-5.1.0'
if (!(Test-Path -LiteralPath "$env:FFMPEG_ROOT\bin\avformat-63.dll")) {
    & $seven x -y "-o$root" $ffmpeg
    if ($LASTEXITCODE) { throw 'FFmpeg extraction failed' }
}
if (!(Test-Path -LiteralPath "$cv\opencv\build\x64\vc16\bin\opencv_world510.dll")) {
    & $seven x -y "-o$cv" $opencv 'opencv\build\*'
    if ($LASTEXITCODE) { throw 'OpenCV extraction failed' }
}
$env:OpenCV_DIR = "$cv\opencv\build\x64\vc16\lib"
$env:PATH = "$env:FFMPEG_ROOT\bin;$cv\opencv\build\x64\vc16\bin;$env:PATH"
