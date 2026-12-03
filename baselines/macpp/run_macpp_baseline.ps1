param(
    [Parameter(Mandatory = $true)]
    [string]$MacppExe,
    [string]$FpfhRadius = "5",
    [string]$InlierTolerance = "0.5",
    [string]$DataRoot = "",
    [string]$PclDllDirs = ""
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $DataRoot) {
    $DataRoot = Join-Path $repoRoot 'data'
}

$adapterExe = Join-Path $repoRoot 'build\Release\cadbridge3d_macpp.exe'
$template = Join-Path $DataRoot 'vr_frame\cad\cad_template_poisson_r0.5mm.pcd'
$scanDir = Join-Path $DataRoot 'vr_frame\preprocessed'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$outDir = Join-Path $repoRoot "results\runs\macpp_$stamp"

if ($PclDllDirs) {
    $env:Path = "$PclDllDirs;$env:Path"
}

foreach ($path in @($adapterExe, $MacppExe, $template)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing required path: $path"
    }
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$views = @(
    @{ tag = 'left'; scene = (Join-Path $scanDir 'left_cleaned.pcd') },
    @{ tag = 'middle'; scene = (Join-Path $scanDir 'middle_cleaned.pcd') },
    @{ tag = 'right'; scene = (Join-Path $scanDir 'right_cleaned.pcd') }
)

$matrices = @()
foreach ($view in $views) {
    $matrix = Join-Path $outDir "T_$($view.tag)_to_template.txt"
    $log = Join-Path $outDir "$($view.tag).log"
    $matrices += $matrix
    & $adapterExe $view.scene $template `
        --macpp --macpp-exe $MacppExe --macpp-workdir $outDir `
        --fpfh-radius $FpfhRadius --macpp-inlier-tol $InlierTolerance `
        --macpp-scale 0.001 --matrix-output $matrix 2>&1 |
        Out-File -LiteralPath $log -Encoding utf8
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $matrix)) {
        throw "MAC++ adapter failed for $($view.tag); see $log"
    }
}

$fusedBase = Join-Path $outDir 'fused_macpp'
& $adapterExe --fuse 1 $fusedBase --ref-frame `
    $views[0].scene $matrices[0] `
    $views[1].scene $matrices[1] `
    $views[2].scene $matrices[2]
if ($LASTEXITCODE -ne 0) { throw 'MAC++ fusion failed.' }

& $adapterExe --evaluate "$fusedBase.pcd" $template `
    (Join-Path $outDir 'macpp_fused_c2p.csv') 0.5
if ($LASTEXITCODE -ne 0) { throw 'MAC++ C2P evaluation failed.' }

Write-Host "MAC++ adapter results: $outDir"
