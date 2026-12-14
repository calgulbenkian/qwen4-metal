import CoreGraphics
import Foundation
import ImageIO

enum IconError: Error { case render, encode, convert }

func drawIcon(pixels: Int, to url: URL) throws {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let context = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: space,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw IconError.render }
    func color(_ rgb: Int) -> CGColor {
        let channels = [16, 8, 0].map { CGFloat((rgb >> $0) & 255) / 255 }
        return CGColor(colorSpace: space, components: channels + [1])!
    }
    let snow = color(0xF4F2EE), kelp = color(0x1F5E5B), tide = color(0x4E6E75), ink = color(0x182226)
    let scale = CGFloat(pixels) / 1024
    context.scaleBy(x: scale, y: scale)
    context.setFillColor(snow)
    context.addPath(CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                           cornerWidth: 185, cornerHeight: 185, transform: nil))
    context.fillPath()

    // Three chamfered planes separated by narrow bands of the tile color.
    context.setStrokeColor(snow)
    context.setLineWidth(pixels <= 32 ? 38 : 26)
    context.setLineJoin(.round)
    for (index, fill) in [ink, tide, kelp].enumerated() {
        let center = CGFloat(358 + 154 * index)
        let vertices: [(CGFloat, CGFloat)] = [
            (-310, -23), (-310, 23), (-36, 154), (36, 154),
            (310, 23), (310, -23), (36, -154), (-36, -154)
        ]
        context.setFillColor(fill)
        context.addLines(between: vertices.map { CGPoint(x: 512 + $0.0, y: center + $0.1) })
        context.closePath()
        context.drawPath(using: .fillStroke)
    }
    // Vault keyhole on the top plane.
    context.setFillColor(snow)
    context.fillEllipse(in: CGRect(x: 454, y: 637, width: 116, height: 116))
    context.addLines(between: [CGPoint(x: 485, y: 667), CGPoint(x: 539, y: 667),
                               CGPoint(x: 554, y: 586), CGPoint(x: 470, y: 586)])
    context.fillPath()
    guard let image = context.makeImage(),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
    else { throw IconError.encode }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw IconError.encode }
}

func makeIcon(output: String) throws {
    let fm = FileManager.default
    let set = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".iconset")
    try fm.createDirectory(at: set, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: set) }
    for size in [16, 32, 128, 256, 512] {
        for scale in [1, 2] {
            let filename = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
            try drawIcon(pixels: size * scale, to: set.appendingPathComponent(filename))
        }
    }
    let tool = Process()
    tool.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
    tool.arguments = ["-c", "icns", set.path, "-o", output]
    try tool.run()
    tool.waitUntilExit()
    guard tool.terminationStatus == 0 else { throw IconError.convert }
}

try makeIcon(output: CommandLine.arguments[1])
