<#
.SYNOPSIS
  Runs llama-server (or llama-cli) on a GGUF with DualLLM's optimized flags, or plain with -Raw.

.DESCRIPTION
  For launches by hand. It reads the GGUF header and free VRAM, then picks in this order:
    1. the local GPU alone, with no RPC, when the model fits there;
    2. the local GPU plus the RPC worker's GPUs, when the model fits in all of them;
    3. for MoE models, the local GPU with the experts in RAM and a VRAM expert cache;
    4. otherwise, llama.cpp's own --fit placement on the local GPU.
  It adds quantized KV cache, flash attention, prompt cache reuse, one slot, and speculative
  decoding: n-gram drafts always, plus an MTP head if the GGUF or a matching file beside it has one.

  Your own llama.cpp arguments go last and win over the defaults.

.PARAMETER Model
  Path to a GGUF, or part of the name of one in llm_models.

.PARAMETER Raw
  No optimizations: only the model, port, context size and your own arguments.

.PARAMETER Cli
  Run llama-cli instead of llama-server.

.PARAMETER LocalOnly
  Never use the RPC worker.

.PARAMETER RpcServer
  host:port of a ggml-rpc-server that serves RpcDevices GPUs. Defaults to $env:DUALLM_RPC, else the
  first "address" in duallm.config.json with port 50052.

.PARAMETER RpcFreeMib
  Free VRAM of each RPC GPU, in worker order. It is assumed, not measured.

.PARAMETER DryRun
  Print the command and stop.

.EXAMPLE
  .\scripts\run-llama-optimized.ps1 qwen35_4b
  .\scripts\run-llama-optimized.ps1 Neon-CSharp -Ctx 32768 --reasoning-budget 512
  .\scripts\run-llama-optimized.ps1 Neon-CSharp -Raw
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true, Position = 0)] [string]$Model,
    [switch]$Raw,
    [switch]$Cli,
    [switch]$LocalOnly,
    [int]$Port = 8085,
    [int]$Ctx = 65536,
    [string]$RpcServer = $env:DUALLM_RPC,
    [int[]]$RpcFreeMib = @(7600, 7800),
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$LlamaArgs = @()
)

$ErrorActionPreference = 'Stop'
$repo      = Split-Path -Parent $PSScriptRoot
$modelsDir = Join-Path $repo 'llm_models'
$binary    = if ($Cli) { 'llama-cli.exe' } else { 'llama-server.exe' }
$exe = 'build-dual', 'build' | ForEach-Object { Join-Path $repo "llama.cpp\$_\bin\Release\$binary" } |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $exe) { throw "$binary is not built (looked in llama.cpp\build-dual and llama.cpp\build)." }

if (Test-Path -LiteralPath $Model) {
    $modelFile = Get-Item -LiteralPath $Model
} else {
    $found = @(Get-ChildItem -LiteralPath $modelsDir -Filter '*.gguf' |
        Where-Object { $_.Name -like "*$Model*" -and $_.Name -notmatch '^(mmproj|mtp)-' })
    if ($found.Count -ne 1) { throw "'$Model' matches $($found.Count) models in ${modelsDir}: $($found.Name -join ', ')" }
    $modelFile = $found[0]
}

$latin1 = [Text.Encoding]::GetEncoding(28591)   # one char per byte, so string offsets are byte offsets

function Read-Head([string]$path, [int]$bytes) {
    $stream = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try {
        $buffer = New-Object byte[] ([Math]::Min([long]$bytes, $stream.Length))
        $filled = 0
        while ($filled -lt $buffer.Length) {
            $count = $stream.Read($buffer, $filled, $buffer.Length - $filled)
            if ($count -eq 0) { break }
            $filled += $count
        }
        return ,$buffer
    } finally { $stream.Dispose() }
}

# A GGUF metadata string entry is key text, uint32 type (8 = string), uint64 length, UTF-8 bytes.
function Get-HeaderString([byte[]]$head, [string]$text, [string]$key) {
    $at = $text.IndexOf($key, [StringComparison]::Ordinal)
    if ($at -lt 0) { return '' }
    $at += $key.Length
    if ([BitConverter]::ToUInt32($head, $at) -ne 8) { return '' }
    $len = [int][BitConverter]::ToUInt64($head, $at + 4)
    if ($len -le 0 -or $len -gt 256) { return '' }
    return [Text.Encoding]::UTF8.GetString($head, $at + 12, $len)
}

# A GGUF metadata entry is the key text, a uint32 type (4 = uint32), then the value.
function Get-HeaderUInt([byte[]]$head, [string]$text, [string]$keySuffix) {
    $at = $text.IndexOf($keySuffix, [StringComparison]::Ordinal)
    if ($at -lt 0) { return 0 }
    $at += $keySuffix.Length
    if ([BitConverter]::ToUInt32($head, $at) -ne 4) { return 0 }
    return [BitConverter]::ToUInt32($head, $at + 4)
}

# llama.cpp keeps the per-layer embedding table on the CPU, so it does not count towards VRAM.
function Get-PerLayerEmbeddingMib([byte[]]$head, [string]$text) {
    $name = 'per_layer_token_embd.weight'
    $at = $text.LastIndexOf($name, [StringComparison]::Ordinal)
    if ($at -lt 0) { return 0 }
    $at += $name.Length
    if ([BitConverter]::ToUInt32($head, $at) -ne 2) { return 0 }
    $elements = [double][BitConverter]::ToUInt64($head, $at + 4) * [BitConverter]::ToUInt64($head, $at + 12)
    $bytesPerElement = @{ 0 = 4; 1 = 2; 2 = 18 / 32; 3 = 20 / 32; 6 = 22 / 32; 7 = 24 / 32; 8 = 34 / 32
        10 = 84 / 256; 11 = 110 / 256; 12 = 144 / 256; 13 = 176 / 256; 14 = 210 / 256; 30 = 2 }
    $type = [int][BitConverter]::ToUInt32($head, $at + 20)
    if (-not $bytesPerElement.ContainsKey($type)) { return 0 }
    return $elements * $bytesPerElement[$type] / 1MB
}

$command = @('--model', $modelFile.FullName, '--ctx-size', "$Ctx")
if (-not $Cli) { $command += '--host', '127.0.0.1', '--port', "$Port" }

if ($Raw) {
    Write-Host 'raw: llama.cpp defaults, no optimizations' -ForegroundColor Yellow
} else {
    $head  = Read-Head $modelFile.FullName 48MB   # metadata, vocabulary and tensor list
    $text  = $latin1.GetString($head)
    $arch  = (Get-HeaderString $head $text 'general.architecture').ToLowerInvariant()
    $isMoe = (Get-HeaderUInt $head $text '.expert_count') -gt 0
    $isRecurrent = $arch -in @('qwen35','qwen35moe','qwen4exp','qwen3next','mamba','mamba2','jamba','falcon_h1','nemotron_h','nemotron_h_moe','granitehybrid','kimi_linear','plamo2','rwkv6','rwkv7')
    $width = Get-HeaderUInt $head $text '.embedding_length'

    $weightsMib = $modelFile.Length / 1MB - (Get-PerLayerEmbeddingMib $head $text)
    # Estimate for KV cache and compute buffers: 1.5 GiB plus 1.5 GiB per 64k tokens of context.
    $neededMib = $weightsMib + 1536 + 1536 * $Ctx / 65536
    $localFree = [int](& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)

    if (-not $RpcServer) {
        $configPath = Join-Path $repo 'duallm.config.json'
        if ((Test-Path $configPath) -and (Get-Content -Raw $configPath) -match '"address"\s*:\s*"([^"]+)"') {
            $RpcServer = "$($Matches[1]):50052"
        }
    }

    $placement = @('--n-gpu-layers', '999', '--device', 'CUDA0')
    $usesRpc = $false
    $usesMoeCache = $false
    if ($neededMib -le $localFree) {
        $where = 'local GPU'
    } else {
        $rpcUp = $false
        if ($RpcServer -and -not $LocalOnly -and $neededMib -le $localFree + ($RpcFreeMib | Measure-Object -Sum).Sum) {
            $rpcHost, $rpcPort = $RpcServer -split ':'
            $socket = New-Object Net.Sockets.TcpClient
            try { $rpcUp = $socket.ConnectAsync($rpcHost, [int]$rpcPort).Wait(1500) } catch { } finally { $socket.Dispose() }
            if (-not $rpcUp) { Write-Warning "No RPC worker at $RpcServer; using the local GPU only." }
        }
        if ($rpcUp) {
            $usesRpc = $true
            $where = 'local GPU + RPC worker'
            $devices = @('CUDA0') + (0..($RpcFreeMib.Count - 1) | ForEach-Object { "RPC$_" })
            # --rpc must come before --device: the RPC devices do not exist until it is parsed.
            $placement = @('--rpc', $RpcServer, '--n-gpu-layers', '999', '--device', ($devices -join ','),
                '--tensor-split', ((@($localFree) + $RpcFreeMib) -join ','))
        } elseif ($isMoe) {
            $usesMoeCache = $true
            $where = 'local GPU, experts in RAM with a VRAM cache'
            $placement += '--cpu-moe', '--moe-cache-mib', "$([int]($localFree * 0.50))", '--moe-cache-cpu-share', '0.0'
        } else {
            $where = 'local GPU, llama.cpp decides how many layers fit'
            $placement = @('--device', 'CUDA0')
        }
    }
    $command += $placement
    $command += '--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q4_0', '--ubatch-size', '1024'
    if (-not $Cli) { $command += '--parallel', '1', '--cache-reuse', '256', '--ctx-checkpoints', '16', '--jinja', '--metrics' }

    # Repeated --spec-type values add up instead of replacing each other, so leave it to the caller's.
    # Live-verified 2026-12-24: draft-mtp crashes over ggml-rpc (ggml-backend.cpp:1372) and hurts creative
    # under MoE cache; ngram-mod regresses DeltaNet/recurrent models over RPC or MoE cache.
    if ($LlamaArgs -notcontains '--spec-type') {
        $mtpAllowed = (-not $usesRpc) -and (-not $usesMoeCache)
        $ngramAllowed = -not ($isRecurrent -and ($usesRpc -or $usesMoeCache))
        $spec = @()
        if ($mtpAllowed -and (Get-HeaderUInt $head $text '.nextn_predict_layers') -gt 0) {
            $spec = @('--spec-type', 'draft-mtp')
        } elseif ($mtpAllowed) {
            foreach ($draft in Get-ChildItem -LiteralPath $modelFile.DirectoryName -Filter 'mtp-*.gguf') {
                $draftHead = Read-Head $draft.FullName 1MB
                if ((Get-HeaderUInt $draftHead $latin1.GetString($draftHead) '.embedding_length_out') -eq $width) {
                    $spec = @('--spec-type', 'draft-mtp', '--model-draft', $draft.FullName)
                    break
                }
            }
        }
        if ($spec.Count -eq 0 -and $ngramAllowed) {
            $spec = @('--spec-type', 'ngram-mod')
        }
        $command += $spec
    }
    Write-Host ("optimized: {0} (needs about {1:n0} MiB, {2:n0} MiB free locally)" -f $where, $neededMib, $localFree) -ForegroundColor Green
}
$command += $LlamaArgs

Write-Host "$exe $($command -join ' ')"
if ($DryRun) { return }
& $exe @command
exit $LASTEXITCODE
