# Windows process timing and peak working set for the Rust security example.
param(
    [ValidateRange(1, 1000)] [int]$Trials = 9,
    [string]$Binary = "$PSScriptRoot/../target/release/examples/security.exe",
    [string]$Case = "$PSScriptRoot/../cases/pglib_opf_case1888_rte.m"
)

$ErrorActionPreference = 'Stop'
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = (Resolve-Path -LiteralPath $Binary).Path
$start.ArgumentList.Add((Resolve-Path -LiteralPath $Case).Path)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true

function Measure-SecurityStudy {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        $peak = 0L
        while (-not $proc.WaitForExit(5)) {
            $proc.Refresh()
            try {
                $peak = [Math]::Max($peak, $proc.PeakWorkingSet64)
            } catch {
                if (-not $proc.HasExited) { throw }
            }
        }
        $wall = $clock.Elapsed.TotalMilliseconds
        if ($proc.ExitCode -ne 0) { throw $stderr.Result }
        if ($peak -eq 0) { throw 'No working set sample' }
        $run = [ordered]@{ process_ms = $wall; peak_bytes = $peak }
        foreach ($line in $stdout.Result.Split([char]10)) {
            if ($line -match '^(\w+) ms=([\d.]+)') {
                $run[$Matches[1] + '_ms'] = [double]::Parse($Matches[2], [Globalization.CultureInfo]::InvariantCulture)
            }
        }
        if (-not $run.Contains('total_ms')) { throw 'No study time reported' }
        return $run
    } finally {
        $proc.Dispose()
    }
}

# Discard one complete run, including its memory sample.
$null = Measure-SecurityStudy
$runs = @(for ($i = 0; $i -lt $Trials; $i++) { Measure-SecurityStudy })
$medians = [ordered]@{}
foreach ($key in $runs[0].Keys) {
    $sorted = @($runs | ForEach-Object { $_[$key] } | Sort-Object)
    $middle = [int][Math]::Floor($Trials / 2)
    $medians[$key] = ($sorted[$middle] + $sorted[$Trials - 1 - $middle]) / 2
}
[ordered]@{
    median = $medians
    max_peak_bytes = ($runs | ForEach-Object { $_.peak_bytes } | Measure-Object -Maximum).Maximum
    runs = $runs
} | ConvertTo-Json -Depth 4
