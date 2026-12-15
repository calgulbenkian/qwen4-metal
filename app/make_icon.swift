import CoreGraphics
import Foundation
import ImageIO

// Programmatic macOS .icns generator for Genkan (玄関).
// Stepped Agari-Kamachi (上がり框) architecture: elevated left inner floor + air-gap threshold
// beam + sunken right entryway on an Aizome Tide (#1B3B48) tile.
// Zero third-party dependencies; compiles with stock macOS CLT swiftc -swift-version 5.

enum IconError: Error { case render, encode, convert }

private func makeColor(_ space: CGColorSpace, _ hex: UInt32, alpha: CGFloat = 1.0) -> CGColor {
    CGColor(colorSpace: space, components: [
        CGFloat((hex >> 16) & 0xFF) / 255.0,
        CGFloat((hex >> 8) & 0xFF) / 255.0,
        CGFloat(hex & 0xFF) / 255.0,
        alpha
    ])!
}

private func chamberPath(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat,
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

private func drawAppIcon(pixels: Int, to url: URL) throws {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(
        data: nil, width: pixels, height: pixels, bitsPerComponent: 8,
        bytesPerRow: 0, space: space,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { throw IconError.render }

    let scale = CGFloat(pixels) / 1000.0
    ctx.translateBy(x: 0, y: CGFloat(pixels))
    ctx.scaleBy(x: scale, y: -scale)

    // Flagship Aizome Tide Dock tile with Washi Bone mark and Seiji Glass beam
    let tileTop = makeColor(space, 0x204756)
    let tileBot = makeColor(space, 0x142F3A)
    let tileBorder = makeColor(space, 0x2D5F6E)
    let fg = makeColor(space, 0xF3F1EB)
    let accent = makeColor(space, 0x86BAC0)

    let tileRect = CGRect(x: 96, y: 96, width: 808, height: 808)
    let tilePath = CGPath(roundedRect: tileRect, cornerWidth: 181, cornerHeight: 181, transform: nil)
    ctx.saveGState()
    ctx.addPath(tilePath)
    ctx.clip()
    if let grad = CGGradient(colorsSpace: space, colors: [tileTop, tileBot] as CFArray, locations: [0.0, 1.0]) {
        ctx.drawLinearGradient(grad, start: CGPoint(x: 500, y: 96), end: CGPoint(x: 500, y: 904), options: [])
    }
    ctx.restoreGState()

    ctx.setStrokeColor(tileBorder)
    ctx.setLineWidth(pixels <= 32 ? 22 : 10)
    ctx.addPath(CGPath(roundedRect: tileRect.insetBy(dx: 5, dy: 5), cornerWidth: 176, cornerHeight: 176, transform: nil))
    ctx.strokePath()

    ctx.saveGState()
    ctx.translateBy(x: 142, y: 142)
    ctx.scaleBy(x: 0.716, y: 0.716)

    let sw: CGFloat = pixels <= 32 ? 88 : 64
    let half = sw / 2.0

    // Elevated left inner floor (y = 126..758)
    ctx.setFillColor(fg)
    ctx.addPath(chamberPath(x: 104, y: 126, w: 328, h: 632, tl: 88, tr: 16, br: 16, bl: 88))
    ctx.fillPath()

    // Sunken right entryway (stepped down 116 units: y = 242..874)
    ctx.setStrokeColor(fg)
    ctx.setLineWidth(sw)
    ctx.setLineJoin(.round)
    ctx.addPath(chamberPath(x: 568 + half, y: 242 + half, w: 328 - sw, h: 632 - sw, tl: 14, tr: 60, br: 60, bl: 14))
    ctx.strokePath()

    // Center Agari-Kamachi threshold seal beam
    let boltW: CGFloat = pixels <= 32 ? 72 : 56
    ctx.setFillColor(accent)
    ctx.addPath(CGPath(roundedRect: CGRect(x: 500 - boltW / 2.0, y: 214, width: boltW, height: 572),
                       cornerWidth: 14, cornerHeight: 14, transform: nil))
    ctx.fillPath()

    ctx.restoreGState()

    guard let image = ctx.makeImage(),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
    else { throw IconError.encode }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw IconError.encode }
}

func run() throws {
    guard CommandLine.arguments.count == 2 else { exit(2) }
    let output = URL(fileURLWithPath: CommandLine.arguments[1])
    let fm = FileManager.default
    let iconset = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".iconset")
    try fm.createDirectory(at: iconset, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: iconset) }

    for size in [16, 32, 128, 256, 512] {
        for mult in [1, 2] {
            let name = "icon_\(size)x\(size)" + (mult == 2 ? "@2x" : "") + ".png"
            try drawAppIcon(pixels: size * mult, to: iconset.appendingPathComponent(name))
        }
    }

    let tool = Process()
    tool.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
    tool.arguments = ["-c", "icns", iconset.path, "-o", output.path]
    try tool.run()
    tool.waitUntilExit()
    guard tool.terminationStatus == 0 else { throw IconError.convert }
}

try run()
