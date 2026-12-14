#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
swift=(/usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O -warnings-as-errors)
mkdir -p build
if [[ "${1:-app}" == test ]]; then
    "${swift[@]}" app/Sources/{Models,ModelDiscovery,Decompiler,Scanner,StrictJSON,Workspace,EngineSupervisor,Workbench}.swift \
        app/Tests/AppTests.swift -o build/test_app
    exec build/test_app
fi
bundle="build/Qwen4 Metal.app/Contents"
mkdir -p "$bundle/MacOS" "$bundle/Resources"
"${swift[@]}" app/Sources/*.swift -o "$bundle/MacOS/Qwen4Metal"
cp build/qwen4-metal "$bundle/MacOS/"
cp tools/q4m_{agent,broker}.py "$bundle/Resources/"
"${swift[@]}" app/make_icon.swift -o build/make_icon
build/make_icon "$bundle/Resources/AppIcon.icns"
cat > "$bundle/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.q4m.workbench</string>
<key>CFBundleName</key><string>Qwen4 Metal</string>
<key>CFBundleExecutable</key><string>Qwen4Metal</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PLIST
/usr/bin/plutil -lint "$bundle/Info.plist"
/usr/bin/codesign --force --deep -s - "${bundle%/Contents}"
/usr/bin/codesign --verify --deep --strict "${bundle%/Contents}"
