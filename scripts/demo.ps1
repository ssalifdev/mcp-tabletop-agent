# Starts the demo session: voice, live viewer, camera check, one scripted grasp slip.
# Cue card: docs\demo.md
#
#   .\scripts\demo.ps1            # the real take (voice)
#   .\scripts\demo.ps1 -Typed     # rehearse by typing (no microphone needed)
#   .\scripts\demo.ps1 -Speed 1.5 # play arm motion faster
#
# Everything a take produces (run states, camera frames, trace) goes to runs\demo\<time>\.
param(
    [switch]$Typed,
    [double]$Speed = 1.0
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$checks = @(
    @{ Path = ".env"; Hint = "copy .env.example to .env and add ANTHROPIC_API_KEY" },
    @{ Path = "assets\franka_emika_panda\panda.xml"; Hint = "run: .venv\Scripts\python scripts\fetch_assets.py" }
)
if (-not $Typed) {
    $model = if ($env:TABLETOP_ASR_MODEL) { $env:TABLETOP_ASR_MODEL }
             elseif (Test-Path "assets\models\Qwen3-ASR-0.6B\config.json") { "assets\models\Qwen3-ASR-0.6B" }
             else { "C:\Qwen3-ASR-0.6B" }
    $checks += @{ Path = "$model\config.json"; Hint = "speech model not found: run .venv\Scripts\python scripts\fetch_assets.py --only-models" }
}
foreach ($c in $checks) {
    if (-not (Test-Path $c.Path)) { Write-Error "missing $($c.Path): $($c.Hint)" }
}

$out = "runs\demo\" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force $out | Out-Null

$demoArgs = @(
    "--backend", "mujoco", "--viewer", "--view-camera", "overview", "--speed", "$Speed",
    "--vision", "warn", "--frames", "$out\frames",
    "--grasp-fail-rate", "0.3", "--fault-seed", "245",   # exactly one slip, on the first grasp
    "--save", $out, "--trace", "$out\trace.jsonl"
)
if ($Typed) { $demoArgs += @("--approve", "ask") } else { $demoArgs += "--voice" }

Write-Host "demo output: $out" -ForegroundColor Cyan
& "$root\.venv\Scripts\tabletop-agent.exe" @demoArgs
