<#
.SYNOPSIS
  Prepares this Windows PC or laptop to serve its NVIDIA GPU to a DualLLM portal as an RPC worker.

.DESCRIPTION
  Run it in PowerShell as administrator on the worker (docs/MULTI_MACHINE.md, "Windows workers"). It:
    1. installs and starts the OpenSSH server, set to start with Windows;
    2. authorizes the portal PC's public key, for administrator and standard accounts alike;
    3. opens the worker ports to the portal PC's address only (a worker started over ssh has no
       desktop, so Windows never offers its usual firewall prompt and the port would stay blocked);
    4. keeps the machine from sleeping while it is on mains power (skip with -KeepAwake:$false).
  It prints the ssh user name, this machine's addresses and its GPU for the portal's config.
  It does not install ggml-rpc-server.exe: build it with scripts\build-llamacpp.ps1 at the portal's
  llama.cpp ref, or copy a build of that ref from the portal PC.

  Safe to run again: it only adds what is missing and replaces its own firewall rule.

.PARAMETER PortalPublicKey
  The portal PC's ssh public key: the one line in its .pub file.

.PARAMETER PortalAddress
  The portal PC's IP address. The worker ports accept connections from this address only.

.PARAMETER Ports
  The worker ports, one per device this machine serves. Default 50052.

.PARAMETER KeepAwake
  Set "sleep after" on mains power to Never. Default on.

.EXAMPLE
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/tur-ky/duallm/main/scripts/setup-windows-worker.ps1))) -PortalPublicKey 'ssh-ed25519 AAAA... portal' -PortalAddress 192.168.1.27
#>
param(
    [Parameter(Mandatory = $true)] [string]$PortalPublicKey,
    [Parameter(Mandatory = $true)] [string]$PortalAddress,
    [int[]]$Ports = @(50052),
    [bool]$KeepAwake = $true
)

$ErrorActionPreference = 'Stop'

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this in PowerShell as administrator (right-click PowerShell, Run as administrator).'
}
$PortalPublicKey = $PortalPublicKey.Trim()
if ($PortalPublicKey -notmatch '^(ssh-ed25519|ssh-rsa|ecdsa-sha2-\S+) [A-Za-z0-9+/=]+') {
    throw 'PortalPublicKey must be one public key line, for example "ssh-ed25519 AAAA... name".'
}
$null = [Net.IPAddress]::Parse($PortalAddress)

# 1. OpenSSH server
$capability = Get-WindowsCapability -Online | Where-Object Name -like 'OpenSSH.Server*' | Select-Object -First 1
if (-not $capability) { throw 'This Windows does not offer the OpenSSH.Server capability.' }
if ($capability.State -ne 'Installed') {
    Write-Host 'Installing OpenSSH Server (needs Windows Update, takes a minute) ...'
    Add-WindowsCapability -Online -Name $capability.Name | Out-Null
}
Set-Service -Name sshd -StartupType Automatic
Start-Service -Name sshd
if (-not (Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -DisplayName 'OpenSSH Server (sshd)' -Direction Inbound `
        -Protocol TCP -LocalPort 22 -Action Allow | Out-Null
}
Write-Host 'OpenSSH server is running and starts with Windows.'

# 2. The portal's key. sshd reads administrators_authorized_keys for members of Administrators and
# ignores their own authorized_keys, so the key goes in both places.
$utf8 = New-Object Text.UTF8Encoding $false
function Add-KeyLine([string]$path) {
    $dir = Split-Path -Parent $path
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $existing = if (Test-Path -LiteralPath $path) { [IO.File]::ReadAllText($path) } else { '' }
    if ($existing -notmatch [regex]::Escape(($PortalPublicKey -split ' ')[1])) {
        if ($existing -ne '' -and -not $existing.EndsWith("`n")) { $existing += "`n" }
        [IO.File]::WriteAllText($path, $existing + $PortalPublicKey + "`n", $utf8)
    }
}
$adminKeys = Join-Path $env:ProgramData 'ssh\administrators_authorized_keys'
Add-KeyLine $adminKeys
# sshd ignores this file unless only Administrators and SYSTEM can touch it (SIDs, so any language works).
& icacls.exe $adminKeys /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F' | Out-Null
Add-KeyLine (Join-Path $env:USERPROFILE '.ssh\authorized_keys')
Write-Host 'Portal key authorized.'

# 3. Worker ports, from the portal PC only, on every network profile.
$ruleName = 'DualLLM RPC workers'
Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort $Ports `
    -RemoteAddress $PortalAddress -Profile Any -Action Allow | Out-Null
Write-Host ("Ports {0} open to {1}." -f ($Ports -join ', '), $PortalAddress)

# 4. Stay awake on mains power: a sleeping worker disappears in the middle of a chat.
if ($KeepAwake) {
    & powercfg.exe /change standby-timeout-ac 0
    & powercfg.exe /change hibernate-timeout-ac 0
    Write-Host 'Sleep on mains power set to Never. (Closing the lid still follows its own setting.)'
}

# What the portal's config needs.
$user = ([Security.Principal.WindowsIdentity]::GetCurrent().Name -split '\\')[-1]
$addresses = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
    ForEach-Object { "$($_.IPAddress) ($($_.InterfaceAlias))" }
Write-Host ''
Write-Host "ssh user:   $user"
Write-Host "addresses:  $($addresses -join ', ')"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    Write-Host "GPU:        $((& nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader) -join '; ')"
} else {
    Write-Host 'GPU:        nvidia-smi not found; install the NVIDIA driver.'
}
Write-Host ''
Write-Host "Next, on the portal PC: ssh $user@<address> hostname   (trusts this machine's host key)"
