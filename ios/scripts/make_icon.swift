import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Foundation
let context = CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 4096, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
context.setFillColor(CGColor(red: 0.13, green: 0.27, blue: 0.20, alpha: 1))
context.fill(CGRect(x: 0, y: 0, width: 1024, height: 1024))
context.setFillColor(CGColor(red: 0.82, green: 0.91, blue: 0.66, alpha: 1))
func pill(_ rect: CGRect, radius: CGFloat) {
    context.addPath(CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil))
    context.fillPath()
}
pill(CGRect(x: 185, y: 462, width: 654, height: 100), radius: 50)
for x in [260, 654] { pill(CGRect(x: x, y: 292, width: 110, height: 440), radius: 50) }
for x in [165, 764] { pill(CGRect(x: x, y: 372, width: 95, height: 280), radius: 45) }
let destination = CGImageDestinationCreateWithURL(URL(fileURLWithPath: CommandLine.arguments[1]) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(destination, context.makeImage()!, nil)
precondition(CGImageDestinationFinalize(destination))
