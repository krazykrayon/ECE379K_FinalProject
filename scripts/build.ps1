param([switch]$Test)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$buildDir = Join-Path $root 'build'
New-Item -ItemType Directory -Force $buildDir | Out-Null
Push-Location $root
try {
    $common = @('-std=c++20', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-pthread', '-Iinclude')
    $sources = @('src/blend_cpu.cpp', 'src/alignment.cpp', 'src/io.cpp', 'src/features.cpp', 'src/homography.cpp', 'src/warp.cpp', 'src/panorama.cpp')
    $objects = @()
    foreach ($source in $sources) {
        $object = Join-Path $buildDir ([IO.Path]::GetFileNameWithoutExtension($source) + '.o')
        & g++ @common '-c' $source '-o' $object
        if ($LASTEXITCODE -ne 0) { throw "$source build failed" }
        $objects += $object
    }
    & g++ @common @objects 'src/main.cpp' '-o' (Join-Path $buildDir 'stitcher.exe')
    if ($LASTEXITCODE -ne 0) { throw 'CLI build failed' }
    if ($Test) {
        foreach ($name in @('blend', 'alignment', 'io', 'features', 'homography', 'warp', 'panorama')) {
            $exe = Join-Path $buildDir "test_$name.exe"
            & g++ @common @objects "tests/test_$name.cpp" '-o' $exe
            if ($LASTEXITCODE -ne 0) { throw "$name build failed" }
            & $exe
            if ($LASTEXITCODE -ne 0) { throw "$name test failed" }
        }
        & python 'tests/test_cli.py' (Join-Path $buildDir 'stitcher.exe')
        if ($LASTEXITCODE -ne 0) { throw 'CLI integration tests failed' }
    }
} finally { Pop-Location }
