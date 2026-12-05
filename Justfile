PluginName       := "TweakShaderSF"
BundleIdentifier := "com.adobe.AfterEffects.{{PluginName}}"
BinaryName       := lowercase(PluginName)
CrateName        := "tweak_shader_sf_ae"

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

TargetDir := env_var_or_default("CARGO_TARGET_DIR", "target")

[windows]
test:
    cargo test --workspace

[windows]
build:
    cargo build
    Copy-Item -Force '{{TargetDir}}\debug\{{CrateName}}.dll' '{{TargetDir}}\debug\{{PluginName}}.aex'

[windows]
release:
    cargo build --release --workspace
    Copy-Item -Force '{{TargetDir}}\release\{{CrateName}}.dll' '{{TargetDir}}\release\{{PluginName}}.aex'

[windows]
deploy: release
    Start-Process PowerShell -Verb runAs -ArgumentList "-command Copy-Item -Force '{{TargetDir}}\release\{{PluginName}}.aex' 'C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\{{PluginName}}.aex'"

[macos]
test:
    cargo test --workspace

[macos]
release:
    cargo build --release --target aarch64-apple-darwin
    cargo build --release --target x86_64-apple-darwin
    mkdir -p '{{TargetDir}}/release/{{PluginName}}.plugin/Contents/MacOS'
    mkdir -p '{{TargetDir}}/release/{{PluginName}}.plugin/Contents/Resources'
    lipo -create -output '{{TargetDir}}/release/{{PluginName}}.plugin/Contents/MacOS/{{PluginName}}' \
        '{{TargetDir}}/aarch64-apple-darwin/release/lib{{CrateName}}.dylib' \
        '{{TargetDir}}/x86_64-apple-darwin/release/lib{{CrateName}}.dylib'
    codesign --force --sign - '{{TargetDir}}/release/{{PluginName}}.plugin'
