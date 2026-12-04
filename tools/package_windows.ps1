# Builds AstroSharp for Windows on ARM64 and x64 and packages both as one Inno Setup
# installer in target\release\bundle\windows\ (the Windows counterpart of
# tools/bundle_macos.sh). The installer puts the native build on each machine.
#
#   powershell -ExecutionPolicy Bypass -File tools\package_windows.ps1
#
# Runs on Windows on ARM. Needs:
#   - the native ARM64 Rust toolchain, with the x64 target added (it needn't be the default):
#       rustup toolchain install stable-aarch64-pc-windows-msvc
#       rustup target add x86_64-pc-windows-msvc --toolchain stable-aarch64-pc-windows-msvc
#   - Visual Studio 2022 Build Tools with "MSVC v143 - VS 2022 C++ ARM64/ARM64EC build tools",
#     "MSVC v143 - VS 2022 C++ x64/x86 build tools", "C++ Clang Compiler for Windows" and the
#     Windows SDK. aws-lc-sys, the crypto library behind HTTPS tracing, needs clang-cl for its
#     ARM64 assembly;
#   - Inno Setup 6 (winget install --id JRSoftware.InnoSetup -e).
# NASM is optional: aws-lc-sys uses it for the x64 build's assembly if it's on the PATH, and
# otherwise the prebuilt objects that ship with the crate.

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

# Native ARM64 compiler even when the default toolchain is x64 (which would run emulated);
# it cross-compiles the x64 build.
$toolchain = 'stable-aarch64-pc-windows-msvc'
if (-not (rustup toolchain list | Select-String -SimpleMatch $toolchain)) {
    throw "The native ARM64 Rust toolchain is missing; install it with: rustup toolchain install $toolchain"
}
# Installer folder name for each Rust target.
$targets = [ordered]@{ 'aarch64-pc-windows-msvc' = 'arm64'; 'x86_64-pc-windows-msvc' = 'x64' }
$installed = rustup target list --installed --toolchain $toolchain
foreach ($target in $targets.Keys) {
    if ($installed -notcontains $target) {
        throw "The $target Rust target is missing; add it with: rustup target add $target --toolchain $toolchain"
    }
}

$iscc = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
if (-not $iscc) {
    $iscc = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $iscc) {
    throw 'Inno Setup 6 not found; install it with: winget install --id JRSoftware.InnoSetup -e'
}

# aws-lc-sys finds clang-cl on the PATH or in Visual Studio's Clang component. Without it,
# MSVC skips the ARM64 assembly and the build fails much later with LNK1181.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$hasClang = (Get-Command clang-cl.exe -ErrorAction SilentlyContinue) -or ((Test-Path $vswhere) -and
    (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property installationPath))
if (-not $hasClang) {
    throw "clang-cl not found; add the 'C++ Clang Compiler for Windows' component to Visual Studio 2022 Build Tools"
}
# Lets aws-lc-sys use its prebuilt x64 assembly objects when NASM isn't installed; it still
# prefers NASM when it's on the PATH.
if (-not $env:AWS_LC_SYS_PREBUILT_NASM) { $env:AWS_LC_SYS_PREBUILT_NASM = '1' }

$version = ((cargo metadata --no-deps --format-version 1 | ConvertFrom-Json).packages |
    Where-Object name -eq 'astrosharp-gui').version

$out = 'target\release\bundle\windows'
$stage = "$out\stage"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
foreach ($target in $targets.Keys) {
    cargo "+$toolchain" build --release --target $target -p astrosharp-gui -p astrosharp-cli
    if ($LASTEXITCODE -ne 0) { throw "cargo build for $target failed" }
    $dir = "$stage\$($targets[$target])"
    New-Item -ItemType Directory -Force $dir | Out-Null
    # The CLI gets a distinct name: Windows file names are case-insensitive, so astrosharp.exe
    # would clash with AstroSharp.exe.
    Copy-Item "target\$target\release\astrosharp-gui.exe" "$dir\AstroSharp.exe"
    Copy-Item "target\$target\release\astrosharp.exe" "$dir\astrosharp-cli.exe"
}

& $iscc /Q "/DAppVersion=$version" "/DSourceDir=$((Resolve-Path $stage).Path)" `
    "/O$((Resolve-Path $out).Path)" tools\windows\astrosharp.iss
if ($LASTEXITCODE -ne 0) { throw 'Inno Setup failed' }
Write-Host "Built $out\AstroSharp-$version-setup.exe"
