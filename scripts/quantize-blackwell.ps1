<#
.SYNOPSIS
  Makes a GGUF from BF16 weights that suits a 12 GB RTX 50-series card, alone or pooled with older cards.

.DESCRIPTION
  Steps: HF folder -> BF16 GGUF -> optional importance matrix -> optional NVFP4 pass -> llama-quantize.
  Finished steps are kept in -WorkDir and reused on the next run.

  Presets
    single-5070-fit      llama-quantize picks a type per tensor to hit -TargetGiB, guided by the
                         importance matrix. Best quality for a given size. Needs an imatrix.
    blackwell-nvfp4      feed-forward and expert matrices in NVFP4, the rest as in Q4_K_M.
    blackwell-mxfp4-moe  llama.cpp's MXFP4_MOE recipe: experts MXFP4, everything else Q8_0. MoE only.

  The two FP4 presets buy prompt-processing speed on the RTX 50 series, not quality or generation
  speed: at the same size, IQ4_XS and Q4_K keep the weights closer to the original. RTX 50 cards also
  round activations to 4 bits for them; set GGML_CUDA_MMQ_PREC=q8 for llama-server to avoid that.

  Always start from BF16 or F16. A file that is already quantized is accepted for -EstimateOnly only.

.PARAMETER Source
  HF model folder (config.json + *.safetensors), or a BF16/F16/F32 .gguf.

.PARAMETER Output
  Result file. Default: <WorkDir>\<source name>.<preset>.gguf

.PARAMETER WorkDir
  Holds the BF16 GGUF (about 2 bytes per parameter), the imatrix and the result. Default: the folder
  of a GGUF source, or -Source's parent for an HF folder.

.PARAMETER TargetGiB
  File size for single-5070-fit. The default leaves 2.4 GiB of the card for the desktop, KV cache and
  compute buffers; -EstimateOnly shows whether that is enough right now.

.PARAMETER TensorType
  Extra llama-quantize overrides, each '<regex>=<type>'. They win over the preset. Example for a model with a
  huge per-layer embedding table: -TensorType 'per_layer_token_embd=iq4_nl'

.PARAMETER Imatrix
  An existing importance matrix to use.

.PARAMETER MakeImatrix
  Run llama-imatrix on -Calibration first. Uses the GPU, so nothing else heavy should be running.

.PARAMETER ImatrixModel
  Model that -MakeImatrix runs. Default: the BF16 GGUF, which is slow when it is larger than RAM. A Q4_K_M
  or better of the same model gives nearly the same matrix much faster.

.PARAMETER Calibration
  Plain-text file for -MakeImatrix. Use text like the model's real work, a few hundred KB or more.

.PARAMETER ImatrixArgs
  Placement flags for llama-imatrix. The default keeps the experts in RAM.

.PARAMETER ToolsDir
  Folder with llama-quantize.exe and llama-imatrix.exe. Default: llama.cpp\build-dual, then llama.cpp\build.

.PARAMETER Python
  Python with torch, transformers, numpy and safetensors, for the HF conversion and the NVFP4 pass.

.PARAMETER ContextSize
  Context length assumed by the VRAM estimate.

.PARAMETER EstimateOnly
  Print the exact file size and an estimate of where it fits. Writes nothing. Needs a .gguf source; any
  quantization of the same model will do, because only the tensor shapes matter.

.EXAMPLE
  .\scripts\quantize-blackwell.ps1 -Source llm_models\gemma-4-26B-A4B-it-WSP-opus-v8-Q4_K_M.gguf -Preset single-5070-fit -EstimateOnly
.EXAMPLE
  .\scripts\quantize-blackwell.ps1 -Source X:\hf_models\gemma-4-26B-A4B-it -Preset single-5070-fit -MakeImatrix -Calibration X:\calib.txt
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][ValidateSet('single-5070-fit', 'blackwell-nvfp4', 'blackwell-mxfp4-moe')][string]$Preset,
    [string]$Output,
    [string]$WorkDir,
    [ValidateRange(1, 1024)][double]$TargetGiB = 9.5,
    [string[]]$TensorType = @(),
    [string]$Imatrix,
    [switch]$MakeImatrix,
    [string]$ImatrixModel,
    [string]$Calibration,
    [string[]]$ImatrixArgs = @('-ngl', '999', '--cpu-moe'),
    [string]$ToolsDir,
    [string]$Python = 'python',
    [ValidateRange(512, 1048576)][int]$ContextSize = 32768,
    [ValidateRange(1, 256)][int]$Threads = [Math]::Max(1, [Environment]::ProcessorCount / 2),
    [switch]$EstimateOnly
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$llamaCpp = Join-Path $repo 'llama.cpp'

function Find-Tool([string]$name, [string]$requiredFlag) {
    $folders = if ($ToolsDir) { @($ToolsDir) } else { 'build-dual', 'build' | ForEach-Object { Join-Path $llamaCpp "$_\bin\Release" } }
    foreach ($folder in $folders) {
        $exe = Join-Path $folder "$name.exe"
        # An older build can sit next to the current one; its files would load but lack options and types.
        if ((Test-Path $exe) -and ((& $exe --help 2>&1 | Out-String) -match [regex]::Escape($requiredFlag))) { return $exe }
    }
    throw "No $name.exe with $requiredFlag in: $($folders -join '; '). Build it with: cmake --build `"$llamaCpp\build-dual`" --config Release --target llama-quantize llama-imatrix"
}

function Invoke-Tool([string]$exe, [string[]]$arguments) {
    Write-Host "> $(Split-Path -Leaf $exe) $($arguments -join ' ')" -ForegroundColor DarkGray
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$(Split-Path -Leaf $exe) failed with exit code $LASTEXITCODE." }
}

function Assert-FreeSpace([string]$path, [double]$neededBytes, [string]$what) {
    $free = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($path)).AvailableFreeSpace
    if ($free -lt $neededBytes + 5GB) {
        throw ('{0} needs about {1:N0} GB on {2} and only {3:N0} GB is free. Pass another -WorkDir.' -f $what, ($neededBytes / 1GB), [IO.Path]::GetPathRoot($path), ($free / 1GB))
    }
}

# Writes to a .partial name first, so an interrupted run never leaves a file that the next run would reuse.
function New-Artifact([string]$path, [scriptblock]$create) {
    if (Test-Path $path) { Write-Host "Reusing $path"; return }
    $partial = [IO.Path]::ChangeExtension($path, '.partial.gguf')
    if (Test-Path $partial) { Remove-Item $partial -Confirm:$false }
    & $create $partial
    Move-Item $partial $path
}

# Metadata and tensor shapes through llama.cpp's own reader.
function Get-ModelInfo([string]$gguf) {
    $code = @'
import json, sys
sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader
reader = GGUFReader(sys.argv[2])
arch = reader.get_field("general.architecture").contents()
def field(key, default=None):
    f = reader.get_field(f"{arch}.{key}")
    return default if f is None else f.contents()
def per_layer(value, count):
    return value if isinstance(value, list) else [value] * count
layers = field("block_count")
heads = field("attention.head_count")
heads = heads[0] if isinstance(heads, list) else heads
embd = field("embedding_length")
kv_heads = per_layer(field("attention.head_count_kv", heads), layers)
key = field("attention.key_length", embd // heads)
value = field("attention.value_length", embd // heads)
window = field("attention.sliding_window", 0)
swa = field("attention.sliding_window_pattern", False)
swa = swa if isinstance(swa, list) else [False] * layers
recurrent = field("attention.recurrent_layers")
if recurrent is None:
    interval = field("full_attention_interval", 0)
    recurrent = [bool(interval) and (i + 1) % interval != 0 for i in range(layers)]
full = short = 0
for i in range(layers):
    if i < len(recurrent) and recurrent[i]:
        continue
    if swa[i]:
        short += kv_heads[i] * (field("attention.key_length_swa", key) + field("attention.value_length_swa", value))
    else:
        full += kv_heads[i] * (key + value)
floats = {"F32", "F16", "BF16"}
quantized = sorted({t.tensor_type.name for t in reader.tensors} - floats)
print(json.dumps({"arch": arch, "experts": field("expert_count", 0), "quantized": quantized,
                  "ple_bytes": sum(int(t.n_bytes) for t in reader.tensors if t.name == "per_layer_token_embd.weight"),
                  "kv_full": full, "kv_swa": short, "window": window}))
'@
    $json = $code | & $Python - (Join-Path $llamaCpp 'gguf-py') $gguf
    if ($LASTEXITCODE -ne 0) { throw "Could not read $gguf with $Python (needs numpy)." }
    $json | ConvertFrom-Json
}

function Assert-PresetSuits($info) {
    if ($Preset -eq 'blackwell-mxfp4-moe' -and -not $info.experts) { throw 'blackwell-mxfp4-moe is for mixture-of-experts models; this one is dense and would come out as plain Q8_0.' }
}

function Show-Fit([double]$fileBytes, $info, [double]$pleBytes) {
    # K and V at q8_0 are 34 bytes per 32 values. A sliding-window cache holds the window plus one micro-batch of 512.
    $kv = 34 / 32 * ($info.kv_full * $ContextSize + $info.kv_swa * [Math]::Min($ContextSize, $info.window + 512))
    $compute = 0.6GB
    $desktop = 0.3GB
    $smi = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($smi) { $desktop = [double]$smi * 1MB }
    $gpuBytes = $fileBytes - $pleBytes + $kv + $compute
    Write-Host ''
    Write-Host ('File             {0,6:N2} GiB' -f ($fileBytes / 1GB))
    if ($pleBytes) { Write-Host ('  of which       {0,6:N2} GiB is the per-layer embedding table, which stays in system RAM' -f ($pleBytes / 1GB)) }
    Write-Host ('KV cache         {0,6:N2} GiB  (q8_0, {1} tokens)' -f ($kv / 1GB), $ContextSize)
    Write-Host ('Compute buffers  {0,6:N2} GiB  (rough guess)' -f ($compute / 1GB))
    Write-Host ('In use now       {0,6:N2} GiB  on the 5070' -f ($desktop / 1GB))
    Write-Host ''
    foreach ($pool in @(@('5070 alone', 11.94, 1), @('5070 + 3070', 19.94, 2), @('5070 + 3070 + 2070', 27.94, 3))) {
        $spare = $pool[1] * 1GB - $desktop - $gpuBytes - ($pool[2] - 1) * $compute
        $verdict = if ($spare -ge 0.25GB) { 'fits' } elseif ($spare -ge 0) { 'tight' } else { 'does not fit' }
        Write-Host ('{0,-20} {1,-13} {2,6:N2} GiB spare' -f $pool[0], $verdict, ($spare / 1GB))
    }
    $largest = 11.94GB - $desktop - $kv - $compute - 0.25GB + $pleBytes
    Write-Host ('Largest file for the 5070 alone right now: {0:N1} GiB' -f ($largest / 1GB))
}

$Source = (Resolve-Path $Source).Path
$isHf = Test-Path $Source -PathType Container
$name = if ($isHf) { Split-Path -Leaf $Source } else { [IO.Path]::GetFileNameWithoutExtension($Source) }
$WorkDir = if ($WorkDir) { [IO.Path]::GetFullPath($WorkDir, (Get-Location).Path) } else { Split-Path -Parent $Source }
if (-not $Output) { $Output = Join-Path $WorkDir "$name.$Preset.gguf" }
$Output = [IO.Path]::GetFullPath($Output, (Get-Location).Path)
$quantize = Find-Tool 'llama-quantize' '--target-size'
$nvfp4Pattern = '(_exps|\d\.ffn_(gate|up|down))\.weight'
# llama-quantize uses the first pattern that matches, so these must come before the preset's own.
$overrides = @($TensorType | ForEach-Object { '--tensor-type', $_ })

if ($EstimateOnly) {
    if ($isHf) { throw '-EstimateOnly needs a .gguf for the tensor shapes. Any quantization of the same model works, for example the one in llm_models.' }
    $info = Get-ModelInfo $Source
    Assert-PresetSuits $info
    $pleBytes = 0
    if ($Preset -eq 'single-5070-fit') {
        Write-Host "llama-quantize will aim for $TargetGiB GiB, so that is the size used here."
        $bytes = $TargetGiB * 1GB
        if ($info.ple_bytes) { Write-Warning 'This model has a large per-layer embedding table in system RAM. Raise -TargetGiB by its size; the fit below ignores it.' }
    }
    else {
        # NVFP4 cannot be dry-run because llama-quantize refuses to create it; q4_0 has the same 4.5 bits per weight.
        $arguments = if ($Preset -eq 'blackwell-mxfp4-moe') { @($Source, 'MXFP4_MOE') } else { @('--tensor-type', "$nvfp4Pattern=q4_0", $Source, 'Q4_K_M') }
        $log = & $quantize --dry-run --allow-requantize @overrides @arguments 2>&1 | Out-String
        if ($log -notmatch 'quant size\s*=\s*([\d.]+) MiB') { throw "llama-quantize --dry-run failed:`n$log" }
        $bytes = [double]$Matches[1] * 1MB
        # The second size is printed only when the type changes.
        if ($log -match 'per_layer_token_embd\.weight.*?size =\s*([\d.]+) MiB(?: ->\s*([\d.]+) MiB)?') { $pleBytes = [double]($Matches[2] ?? $Matches[1]) * 1MB }
    }
    Show-Fit $bytes $info $pleBytes
    return
}

if ($MakeImatrix -and -not $Calibration) { throw '-MakeImatrix needs -Calibration <text file>.' }
if ($Preset -eq 'single-5070-fit' -and -not $Imatrix -and -not $MakeImatrix) { throw 'single-5070-fit needs -Imatrix <file> or -MakeImatrix.' }
if (Test-Path $Output) { throw "$Output already exists." }
New-Item -ItemType Directory -Force $WorkDir | Out-Null

$bf16 = $Source
if ($isHf) {
    $bf16 = Join-Path $WorkDir "$name.BF16.gguf"
    $weightBytes = (Get-ChildItem $Source -File | Where-Object Name -match '\.safetensors' | Where-Object Extension -ne '.json' | Measure-Object Length -Sum).Sum
    if (-not (Test-Path $bf16)) { Assert-FreeSpace $bf16 $weightBytes 'The BF16 GGUF' }
    New-Artifact $bf16 { param($partial) Invoke-Tool $Python @((Join-Path $llamaCpp 'convert_hf_to_gguf.py'), $Source, '--outtype', 'bf16', '--outfile', $partial) }
}

$info = Get-ModelInfo $bf16
if ($info.quantized) { throw "$bf16 already contains $($info.quantized -join ', '). Start from BF16 or F16 weights: re-quantizing loses quality twice." }
Assert-PresetSuits $info

if ($MakeImatrix) {
    $Imatrix = Join-Path $WorkDir "$name.imatrix.gguf"
    $imatrixTool = Find-Tool 'llama-imatrix' '--output-frequency'
    New-Artifact $Imatrix {
        param($partial)
        Invoke-Tool $imatrixTool (@('-m', $(if ($ImatrixModel) { (Resolve-Path $ImatrixModel).Path } else { $bf16 }), '-f', (Resolve-Path $Calibration).Path, '-o', $partial, '-c', '512', '--chunks', '200') + $ImatrixArgs)
    }
}

$quantizeInput = $bf16
if ($Preset -eq 'blackwell-nvfp4') {
    $quantizeInput = Join-Path $WorkDir "$name.nvfp4-pass.gguf"
    if (-not (Test-Path $quantizeInput)) { Assert-FreeSpace $quantizeInput ((Get-Item $bf16).Length * 0.6) 'The NVFP4 intermediate file' }
    New-Artifact $quantizeInput {
        param($partial)
        Invoke-Tool $Python @((Join-Path $PSScriptRoot 'nvfp4-gguf.py'), $bf16, $partial, '--tensors', $nvfp4Pattern, '--threads', "$Threads",
            '--ggml-base', (Join-Path (Split-Path -Parent $quantize) 'ggml-base.dll'), '--gguf-py', (Join-Path $llamaCpp 'gguf-py'))
    }
}

Assert-FreeSpace $Output ((Get-Item $bf16).Length * 0.4) 'The quantized GGUF'
$arguments = @(if ($Imatrix) { '--imatrix', (Resolve-Path $Imatrix).Path }) + $overrides
$type = 'Q4_K_M'
switch ($Preset) {
    # The state file stores the per-tensor scores, so another -TargetGiB is quick. The type argument is
    # ignored with --target-size, but leaving it out makes llama-quantize swallow the thread count.
    'single-5070-fit' { $arguments += '--target-size', ($TargetGiB.ToString([cultureinfo]::InvariantCulture) + 'g'), '--state-file', (Join-Path $WorkDir "$name.bpw_state") }
    'blackwell-nvfp4' { $arguments += '--tensor-type', "$nvfp4Pattern=nvfp4" }
    'blackwell-mxfp4-moe' { $type = 'MXFP4_MOE' }
}
New-Artifact $Output { param($partial) Invoke-Tool $quantize ($arguments + @($quantizeInput, $partial, $type, "$Threads")) }
Show-Fit (Get-Item $Output).Length $info (Get-ModelInfo $Output).ple_bytes
Write-Host "`nDone: $Output"
if ($quantizeInput -ne $bf16) { Write-Host "The intermediate $quantizeInput is no longer needed." }
