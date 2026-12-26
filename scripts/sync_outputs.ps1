# Mirror /home/ju/minecraft-s2s1/outputs/ from ada WSL2 to C:\minecraft-s2s1\outputs\
# Binary-safe over SSH (skips files that already exist locally with the same byte size).
param(
    [string]$RemoteHost = "ada",
    [string]$RemoteRoot = "/home/ju/minecraft-s2s1/outputs",
    [string]$LocalRoot = "C:\minecraft-s2s1\outputs"
)

$ErrorActionPreference = "Stop"

$pyList = @'
import os, json
root = "/home/ju/minecraft-s2s1/outputs"
items = []
if os.path.isdir(root):
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            fp = os.path.join(dirpath, fn)
            rel = os.path.relpath(fp, root).replace("\\", "/")
            items.append({"rel": rel, "size": os.path.getsize(fp)})
print(json.dumps(items))
'@

$jsonOut = $pyList | ssh -o BatchMode=yes $RemoteHost "wsl -d Ubuntu-24.04 -u ju -- /home/ju/venvs/minestudio/bin/python -u -"
$files = $jsonOut | ConvertFrom-Json

New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null
$copied = 0
$skipped = 0

foreach ($item in $files) {
    $rel = $item.rel
    $remoteSize = [int64]$item.size
    $localPath = Join-Path $LocalRoot ($rel -replace "/", "\")
    $localDir = Split-Path -Parent $localPath
    New-Item -ItemType Directory -Force -Path $localDir | Out-Null

    if ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $remoteSize)) {
        $skipped++
        continue
    }

    Write-Host "Syncing $rel ($([math]::Round($remoteSize/1MB, 2)) MB)..."
    $remoteFile = "$RemoteRoot/$rel"
    $b64 = (ssh -o BatchMode=yes $RemoteHost "wsl -d Ubuntu-24.04 -u ju -- base64 -w 0 '$remoteFile'") -join ""
    [IO.File]::WriteAllBytes($localPath, [Convert]::FromBase64String($b64))
    $copied++
}

Write-Host "Sync complete: $copied copied, $skipped already up-to-date -> $LocalRoot"
