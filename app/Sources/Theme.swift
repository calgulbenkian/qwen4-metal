import AppKit
import SwiftUI

// MARK: - Genkan (玄関) Design Tokens, Stepped Mark & Japanese Material System
// Daylight = Yukiguni Washi + Aizome Tide · Dark = Yakisugi Charred Cedar.
// Zero third-party packages; compiles cleanly with stock CLT swiftc -swift-version 5.

enum GenkanPalette {
    private static func dynamic(light: UInt32, dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            let hex = isDark ? dark : light
            return NSColor(
                srgbRed: CGFloat((hex >> 16) & 0xFF) / 255.0,
                green: CGFloat((hex >> 8) & 0xFF) / 255.0,
                blue: CGFloat(hex & 0xFF) / 255.0,
                alpha: 1.0
            )
        })
    }

    // Surfaces
    static let washi = dynamic(light: 0xF6F5F1, dark: 0x161412)
    static let shiro = dynamic(light: 0xFFFFFF, dark: 0x1F1C19)
    static let shoji = dynamic(light: 0xEEF2F0, dark: 0x1A2220)
    static let kumiko = dynamic(light: 0xD8DDD9, dark: 0x312D28)
    static let segTrack = dynamic(light: 0xE7EAE6, dark: 0x262320)

    // Ink
    static let sumi = dynamic(light: 0x1A1D20, dark: 0xF3F1EB)
    static let nezumi = dynamic(light: 0x535B61, dark: 0xA69F95)

    // Brand & Threshold Accent
    static let aizome = dynamic(light: 0x1B3B48, dark: 0x86BAC0)
    static let aizomeInk = dynamic(light: 0xFFFFFF, dark: 0x161412)
    static let seiji = dynamic(light: 0x2A5E66, dark: 0x86BAC0)
    static let seijiMist = dynamic(light: 0xE2EFEF, dark: 0x1C2F31)

    // Semantic Status (Shu-iro strictly for Stop, blocked secrets & diff removals)
    static let matu = dynamic(light: 0x1E6346, dark: 0x73C09A)
    static let matuTint = dynamic(light: 0xEAF5F0, dark: 0x182921)
    static let shu = dynamic(light: 0xB83B2A, dark: 0xE57867)
    static let shuTint = dynamic(light: 0xFDF1EF, dark: 0x2E1A17)
    static let kitsune = dynamic(light: 0x8A5316, dark: 0xD9A96A)
    static let kitsuneTint = dynamic(light: 0xFBF4EA, dark: 0x2B2217)
}

enum GenkanMetrics {
    static let radiusControl: CGFloat = 6
    static let radiusPane: CGFloat = 8
    static let hairlineWidth: CGFloat = 1
    static let footerHeight: CGFloat = 30
    static let readingMaxWidth: CGFloat = 780
}

extension AppAppearanceTheme {
    var displayName: String {
        switch self {
        case .snowCountry: return "Yukiguni Washi (Light)"
        case .cedarDark: return "Yakisugi Cedar (Dark)"
        case .tottoriSlate: return "Follow macOS"
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .snowCountry: return .light
        case .cedarDark: return .dark
        case .tottoriSlate: return nil
        }
    }

    var paper: Color { GenkanPalette.washi }
    var ink: Color { GenkanPalette.aizome }
    var warningInk: Color { GenkanPalette.kitsune }
    var warningFill: Color { GenkanPalette.kitsuneTint }
}

extension Font {
    static let code = Font.system(size: 12, design: .monospaced).monospacedDigit()
    static let workbench = Font.system(size: 13.5)
    static let gkTitle = Font.system(size: 20, weight: .semibold)
    static let gkHeading = Font.system(size: 14, weight: .semibold)
    static let gkBody = Font.system(size: 13.5, weight: .regular)
    static let gkControl = Font.system(size: 12.5, weight: .medium)
    static let gkCode = Font.system(size: 12, weight: .regular, design: .monospaced).monospacedDigit()
    static let gkFooter = Font.system(size: 11.5, weight: .regular).monospacedDigit()

    static func gkDisplay(_ size: CGFloat) -> Font {
        if NSFont(name: "GenkanKamachi-Bold", size: size) != nil {
            return .custom("GenkanKamachi-Bold", size: size)
        }
        return .system(size: size, weight: .semibold)
    }

    /// Reserved strictly for About panel & splash covers — never working/approval screens.
    static func gkKigumi(_ size: CGFloat) -> Font {
        if NSFont(name: "GenkanKamachi-Kigumi", size: size) != nil {
            return .custom("GenkanKamachi-Kigumi", size: size)
        }
        return gkDisplay(size)
    }
}

// MARK: - Stepped Agari-Kamachi Vector Mark

struct GenkanMark: View {
    var state: GenkanMarkState = .sealed
    var size: CGFloat = 18
    var monochrome: Bool = false

    private func chamberPath(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat,
                             tl: CGFloat, tr: CGFloat, br: CGFloat, bl: CGFloat) -> Path {
        var p = Path()
        let x2 = x + w, y2 = y + h
        p.move(to: CGPoint(x: x + tl, y: y))
        p.addLine(to: CGPoint(x: x2 - tr, y: y))
        p.addQuadCurve(to: CGPoint(x: x2, y: y + tr), control: CGPoint(x: x2, y: y))
        p.addLine(to: CGPoint(x: x2, y: y2 - br))
        p.addQuadCurve(to: CGPoint(x: x2 - br, y: y2), control: CGPoint(x: x2, y: y2))
        p.addLine(to: CGPoint(x: x + bl, y: y2))
        p.addQuadCurve(to: CGPoint(x: x, y: y2 - bl), control: CGPoint(x: x, y: y2))
        p.addLine(to: CGPoint(x: x, y: y + tl))
        p.addQuadCurve(to: CGPoint(x: x + tl, y: y), control: CGPoint(x: x, y: y))
        p.closeSubpath()
        return p
    }

    var body: some View {
        Canvas { ctx, canvasSize in
            let s = min(canvasSize.width, canvasSize.height) / 1000.0
            let sw = 64.0 * s
            let half = sw / 2.0
            let mainStyle: GraphicsContext.Shading = monochrome ? .foreground : .color(GenkanPalette.aizome)
            let accentStyle: GraphicsContext.Shading = monochrome ? .foreground : .color(GenkanPalette.seiji)

            // Elevated left inner floor (y = 126..758)
            if state == .asleep {
                let left = chamberPath(x: 104 * s + half, y: 126 * s + half, w: 328 * s - sw, h: 632 * s - sw,
                                       tl: 60 * s, tr: 14 * s, br: 14 * s, bl: 60 * s)
                ctx.stroke(left, with: mainStyle, style: StrokeStyle(lineWidth: sw, lineJoin: .round))
            } else {
                let left = chamberPath(x: 104 * s, y: 126 * s, w: 328 * s, h: 632 * s,
                                       tl: 88 * s, tr: 16 * s, br: 16 * s, bl: 88 * s)
                ctx.fill(left, with: mainStyle)
            }

            // Sunken right entryway (stepped down 116 units: y = 242..874)
            let right = chamberPath(x: 568 * s + half, y: 242 * s + half, w: 328 * s - sw, h: 632 * s - sw,
                                    tl: 14 * s, tr: 60 * s, br: 60 * s, bl: 14 * s)
            ctx.stroke(right, with: mainStyle, style: StrokeStyle(lineWidth: sw, lineJoin: .round))

            // Center Agari-Kamachi threshold seal / stepping bridge
            if state == .passthrough {
                let b1 = Path(roundedRect: CGRect(x: 448 * s, y: 462 * s, width: 104 * s, height: 76 * s), cornerRadius: 14 * s)
                let b2 = Path(roundedRect: CGRect(x: 656 * s, y: 520 * s, width: 128 * s, height: 76 * s), cornerRadius: 14 * s)
                ctx.fill(b1, with: accentStyle)
                ctx.fill(b2, with: accentStyle)
            } else {
                let beam = Path(roundedRect: CGRect(x: 472 * s, y: 214 * s, width: 56 * s, height: 572 * s), cornerRadius: 14 * s)
                ctx.fill(beam, with: state == .sealed ? accentStyle : mainStyle)
            }
        }
        .frame(width: size, height: size)
        .accessibilityLabel(Text("Genkan"))
    }
}

/// Pure AppKit 18pt monochrome template image for macOS MenuBarExtra.
enum GenkanMenuBarIcon {
    private static func chamberCGPath(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat,
                                      tl: CGFloat, tr: CGFloat, br: CGFloat, bl: CGFloat) -> CGPath {
        let p = CGMutablePath()
        let x2 = x + w, y2 = y + h
        p.move(to: CGPoint(x: x + tl, y: y))
        p.addLine(to: CGPoint(x: x2 - tr, y: y))
        p.addQuadCurve(to: CGPoint(x: x2, y: y + tr), control: CGPoint(x: x2, y: y))
        p.addLine(to: CGPoint(x: x2, y: y2 - br))
        p.addQuadCurve(to: CGPoint(x: x2 - br, y: y2), control: CGPoint(x: x2, y: y2))
        p.addLine(to: CGPoint(x: x + bl, y: y2))
        p.addQuadCurve(to: CGPoint(x: x, y: y2 - bl), control: CGPoint(x: x, y: y2))
        p.addLine(to: CGPoint(x: x, y: y + tl))
        p.addQuadCurve(to: CGPoint(x: x + tl, y: y), control: CGPoint(x: x, y: y))
        p.closeSubpath()
        return p
    }

    static func templateImage(state: GenkanMarkState) -> NSImage {
        let img = NSImage(size: NSSize(width: 18, height: 18), flipped: true) { rect in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let scale = min(rect.width, rect.height) / 18.0
            ctx.scaleBy(x: scale, y: scale)
            ctx.setFillColor(NSColor.black.cgColor)
            ctx.setStrokeColor(NSColor.black.cgColor)
            ctx.setLineJoin(.round)

            if state == .asleep {
                ctx.setLineWidth(1.5)
                ctx.addPath(chamberCGPath(x: 1.75, y: 2.25, w: 5.0, h: 11.2, tl: 1.7, tr: 0.4, br: 0.4, bl: 1.7))
                ctx.strokePath()
            } else {
                ctx.addPath(chamberCGPath(x: 1.0, y: 1.5, w: 6.25, h: 12.6, tl: 2.0, tr: 0.5, br: 0.5, bl: 2.0))
                ctx.fillPath()
            }

            ctx.setLineWidth(1.5)
            ctx.addPath(chamberCGPath(x: 11.5, y: 4.55, w: 4.75, h: 11.2, tl: 0.4, tr: 1.7, br: 1.7, bl: 0.4))
            ctx.strokePath()

            if state == .passthrough {
                ctx.addPath(CGPath(roundedRect: CGRect(x: 7.8, y: 7.7, width: 2.4, height: 2.4), cornerWidth: 0.6, cornerHeight: 0.6, transform: nil))
                ctx.fillPath()
                ctx.addPath(CGPath(roundedRect: CGRect(x: 12.75, y: 9.0, width: 2.2, height: 2.4), cornerWidth: 0.6, cornerHeight: 0.6, transform: nil))
                ctx.fillPath()
            } else {
                ctx.addPath(CGPath(roundedRect: CGRect(x: 8.35, y: 3.4, width: 1.35, height: 11.2), cornerWidth: 0.65, cornerHeight: 0.65, transform: nil))
                ctx.fillPath()
            }
            return true
        }
        img.isTemplate = true
        return img
    }
}

/// Restrained Shu-iro vermilion 玄 colophon seal — strictly for About Genkan window.
struct GenkanHanko: View {
    var size: CGFloat = 28

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.16)
                .fill(Color(red: 0.722, green: 0.231, blue: 0.165))
            RoundedRectangle(cornerRadius: size * 0.12)
                .stroke(Color(red: 0.965, green: 0.961, blue: 0.945).opacity(0.65), lineWidth: 1)
                .padding(2)
            Text("玄")
                .font(.custom("Hiragino Mincho ProN", size: size * 0.56))
                .foregroundStyle(Color(red: 0.965, green: 0.961, blue: 0.945))
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

// MARK: - Quiet Genkan Button Styles & Diff Views

struct GenkanPrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.gkControl.weight(.semibold))
            .foregroundStyle(GenkanPalette.aizomeInk)
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background(
                GenkanPalette.aizome.opacity(configuration.isPressed ? 0.85 : 1.0),
                in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
            )
            .opacity(isEnabled ? 1.0 : 0.68)
    }
}

struct GenkanSecondaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.gkControl)
            .foregroundStyle(GenkanPalette.sumi)
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(
                GenkanPalette.shiro.opacity(configuration.isPressed ? 0.85 : 1.0),
                in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
            )
            .overlay(
                RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
                    .stroke(GenkanPalette.kumiko, lineWidth: GenkanMetrics.hairlineWidth)
            )
            .opacity(isEnabled ? 1.0 : 0.68)
    }
}

struct GenkanStopButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.gkControl.weight(.semibold))
            .foregroundStyle(GenkanPalette.shu)
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(
                GenkanPalette.shuTint.opacity(configuration.isPressed ? 0.82 : 1.0),
                in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
            )
            .overlay(
                RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
                    .stroke(GenkanPalette.shu, lineWidth: GenkanMetrics.hairlineWidth)
            )
            .opacity(isEnabled ? 1.0 : 0.68)
    }
}

struct SourcePane: View {
    let text: String
    var maxHeight: CGFloat = 340

    var body: some View {
        ScrollView([.vertical, .horizontal]) {
            Text(verbatim: text)
                .font(.gkCode)
                .foregroundStyle(GenkanPalette.sumi)
                .fixedSize()
                .textSelection(.enabled)
                .padding(12)
        }
        .frame(maxWidth: .infinity, minHeight: 140, maxHeight: maxHeight, alignment: .topLeading)
        .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl))
        .overlay(
            RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
                .stroke(GenkanPalette.kumiko, lineWidth: GenkanMetrics.hairlineWidth)
        )
    }
}

struct GenkanDiffView: View {
    let diff: String
    @Binding var wrap: Bool

    var body: some View {
        Toggle("Wrap lines", isOn: $wrap).toggleStyle(.checkbox).font(.gkControl)
        ScrollView(wrap ? [.vertical] : [.vertical, .horizontal]) {
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(diff.components(separatedBy: "\n").enumerated()), id: \.offset) { _, line in
                    Text(verbatim: line.isEmpty ? " " : line)
                        .font(.gkCode)
                        .fixedSize(horizontal: !wrap, vertical: true)
                        .foregroundStyle(lineColor(line))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 3)
                        .background(lineFill(line), in: Rectangle())
                }
            }
            .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, minHeight: 120, maxHeight: 360, alignment: .topLeading)
        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl))
        .overlay(
            RoundedRectangle(cornerRadius: GenkanMetrics.radiusControl)
                .stroke(GenkanPalette.kumiko, lineWidth: GenkanMetrics.hairlineWidth)
        )
    }

    private func lineColor(_ line: String) -> Color {
        if line.hasPrefix("- ") { return GenkanPalette.shu }
        if line.hasPrefix("+ ") { return GenkanPalette.matu }
        if line.hasPrefix("---") || line.hasPrefix("+++") { return GenkanPalette.sumi }
        return GenkanPalette.nezumi
    }

    private func lineFill(_ line: String) -> Color {
        if line.hasPrefix("- ") { return GenkanPalette.shuTint }
        if line.hasPrefix("+ ") { return GenkanPalette.matuTint }
        if line.hasPrefix("---") || line.hasPrefix("+++") { return GenkanPalette.washi }
        return .clear
    }
}
