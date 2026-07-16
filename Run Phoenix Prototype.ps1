[CmdletBinding()]
param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$WslPython = "/home/ben/photo3d-pipeline/.venv/bin/python"
)

$ErrorActionPreference = "Stop"
$Repo = $PSScriptRoot
$RepoWsl = "/mnt/" + $Repo.Substring(0, 1).ToLowerInvariant() + "/" + `
    $Repo.Substring(3).Replace("\", "/")
$Envelope = "../jobs-ai/stage2-phoenix-fresh-hybrid-v1/stage2/runs/phoenix-fresh-hybrid-hq-v1/steps/vggt_envelope/envelope"
$Video = "../jobs-ai/stage2-phoenix-fresh-hybrid-v1/raw/IMG_1901.MOV"
$Carrier = "../jobs-ai/stage2-phoenix-core-v1-20260715/stage2/runs/phoenix-core-hq500k-v1/exports/model_normalized.stl"
$Alignment = "$Envelope/report.json"

function Invoke-Prototype([string]$Command) {
    & wsl.exe -d $Distro --cd $RepoWsl -- bash -lc "PYTHONPATH=src $WslPython $Command"
    if ($LASTEXITCODE -ne 0) {
        throw "Prototype stage failed with exit code $LASTEXITCODE`: $Command"
    }
}

Invoke-Prototype "-m vggt_dsine_refiner import-vggt --envelope '$Envelope' --source-video '$Video' --output artifacts/phoenix/input-manifest.json"
Invoke-Prototype "-m vggt_dsine_refiner render-vggt --envelope '$Envelope' --output-dir artifacts/phoenix/ray_hits --resume"
Invoke-Prototype "-m vggt_dsine_refiner prepare-dsine --envelope '$Envelope' --output-dir artifacts/phoenix/dsine_input"
Invoke-Prototype "workers/dsine_infer.py --dsine-root vendor/DSINE --checkpoint checkpoints/exp001_cvpr2024/dsine.pt --input-index artifacts/phoenix/dsine_input/index.json --output-dir artifacts/phoenix/dsine_output --device cuda --resume"
Invoke-Prototype "-m vggt_dsine_refiner integrate-dsine --envelope '$Envelope' --normals-dir artifacts/phoenix/dsine_output/normals --ray-hits-dir artifacts/phoenix/ray_hits --output-dir artifacts/phoenix/integrated_views"
Invoke-Prototype "-m vggt_dsine_refiner fit-mesh --envelope '$Envelope' --observations-dir artifacts/phoenix/integrated_views --output artifacts/phoenix/exports/phoenix_vggt_dsine_native.stl --min-views 2 --max-displacement-fraction 0.01"
Invoke-Prototype "workers/transfer_to_carrier.py --carrier '$Carrier' --source-fit artifacts/phoenix/exports/phoenix_vggt_dsine_native.npz --alignment-report '$Alignment' --output artifacts/phoenix/exports/phoenix_dsine_carrier_v2_conservative.stl --min-views 3 --max-match-distance 0.01 --min-normal-dot 0.7 --max-displacement 0.002 --smoothing-iterations 4 --smoothing-weight 0.35"

$Output = Join-Path $Repo "artifacts\phoenix\exports\phoenix_dsine_carrier_v2_conservative.stl"
$Hash = (Get-FileHash -LiteralPath $Output -Algorithm SHA256).Hash
Write-Host "Phoenix prototype succeeded: $Output"
Write-Host "SHA256: $Hash"
