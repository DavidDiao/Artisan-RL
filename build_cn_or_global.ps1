# Auto-detect XIVLauncherCN / XIVLauncher and build/deploy Artisan-RL to devPlugins\Artisan
param(
    [string]$LauncherRoot = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

# Auto-initialize required PunishLib and KamiToolKit submodules if directories are empty
if (-not (Test-Path (Join-Path $RepoRoot "PunishLib\PunishLib\PunishLib.csproj")) -or
    -not (Test-Path (Join-Path $RepoRoot "KamiToolKit\KamiToolKit.csproj"))) {
    Write-Host "[Artisan-RL] 正在初始化 PunishLib / KamiToolKit 子模块..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    git submodule update --init --depth 1 PunishLib KamiToolKit
    Pop-Location
}

if ([string]::IsNullOrWhiteSpace($LauncherRoot)) {
    $cnPath = Join-Path $env:APPDATA "XIVLauncherCN"
    $glPath = Join-Path $env:APPDATA "XIVLauncher"
    if (Test-Path (Join-Path $cnPath "addon\Hooks\dev\Dalamud.dll")) {
        $LauncherRoot = $cnPath
        Write-Host "[Artisan-RL] 已自动识别国服卫月环境: $LauncherRoot" -ForegroundColor Cyan
    } elseif (Test-Path (Join-Path $glPath "addon\Hooks\dev\Dalamud.dll")) {
        $LauncherRoot = $glPath
        Write-Host "[Artisan-RL] 已自动识别国际服卫月环境: $LauncherRoot" -ForegroundColor Cyan
    } else {
        throw "未在 %APPDATA%\XIVLauncherCN 或 %APPDATA%\XIVLauncher 找到 addon\Hooks\dev\Dalamud.dll，请先启动一次卫月或通过 -LauncherRoot 指定卫月数据目录。"
    }
}

$DalamudLibPath = Join-Path $LauncherRoot "addon\Hooks\dev\"
$DevPluginDir   = Join-Path $LauncherRoot "devPlugins\Artisan\"
New-Item -ItemType Directory -Force -Path $DevPluginDir | Out-Null

# Set DALAMUD_HOME so both KamiToolKit (Dalamud.NET.Sdk) and PunishLib resolve the same Dalamud SDK directory
$env:DALAMUD_HOME = $DalamudLibPath

# Auto-detect local Dalamud target .NET framework version (e.g. net9.0-windows7.0 vs net10.0-windows7.0)
$TargetTfm = "net10.0-windows7.0"
$DalamudAsmPath = Join-Path $DalamudLibPath "Dalamud.dll"
if (Test-Path $DalamudAsmPath) {
    $bytes = [System.IO.File]::ReadAllBytes($DalamudAsmPath)
    $ascii = [System.Text.Encoding]::ASCII.GetString($bytes)
    if ($ascii -match "\.NETCoreApp,Version=v9\.0") {
        $TargetTfm = "net9.0-windows7.0"
    } elseif ($ascii -match "\.NETCoreApp,Version=v8\.0") {
        $TargetTfm = "net8.0-windows7.0"
    }
}
Write-Host "[Artisan-RL] 使用 Dalamud SDK: $DalamudLibPath (TargetFramework=$TargetTfm)" -ForegroundColor Green

$WeightsPath = Join-Path $RepoRoot "Artisan\Assets\rl_policy_v3.bin"
if (-not (Test-Path $WeightsPath)) {
    throw "未找到 RL 权重文件: $WeightsPath"
}

$BuildOutDir = Join-Path $RepoRoot "Artisan\bin\Release"
dotnet build (Join-Path $RepoRoot "Artisan\Artisan.csproj") `
    -c Release `
    -p:DalamudLibPath="$DalamudLibPath" `
    -p:TargetFramework="$TargetTfm" `
    -p:RestorePackagesWithLockFile=false

if ($LASTEXITCODE -ne 0) {
    throw "dotnet build 编译失败 (ExitCode=$LASTEXITCODE)"
}

Copy-Item -Path (Join-Path $BuildOutDir "*") -Destination $DevPluginDir -Recurse -Force

Write-Host "`n[Artisan-RL] 编译并部署完成！输出目录: $DevPluginDir" -ForegroundColor Green
Write-Host "请在游戏内【卫月设置 (/xlsettings) -> 实验性 -> 开发插件路径】添加 $DevPluginDir（并先禁用官方原版 Artisan），然后在插件列表中启用 Artisan (RL 汉化增强版)。" -ForegroundColor Yellow
