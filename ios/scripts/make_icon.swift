import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum IconVariant {
    case primary
    case dark
    case tinted
}

func makeSRGBColor(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> CGColor {
    CGColor(colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, components: [r, g, b, 1])!
}

func fillRounded(_ ctx: CGContext, _ rect: CGRect, r: CGFloat, fill: CGColor) {
    ctx.setFillColor(fill)
    let cr = min(r, min(rect.width, rect.height) / 2)
    ctx.addPath(CGPath(roundedRect: rect, cornerWidth: cr, cornerHeight: cr, transform: nil))
    ctx.fillPath()
}

func renderIcon(size: Int, variant: IconVariant) -> CGImage {
    let isGrayscale = (variant == .tinted)
    let colorSpace = isGrayscale
        ? CGColorSpace(name: CGColorSpace.genericGrayGamma2_2)!
        : CGColorSpace(name: CGColorSpace.sRGB)!
    let bitmapInfo: UInt32 = isGrayscale
        ? CGImageAlphaInfo.none.rawValue
        : CGImageAlphaInfo.noneSkipLast.rawValue
    let bytesPerRow = isGrayscale ? size : size * 4

    let ctx = CGContext(
        data: nil,
        width: size,
        height: size,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    )!

    let scale = CGFloat(size) / 1024.0
    ctx.translateBy(x: 0, y: CGFloat(size))
    ctx.scaleBy(x: scale, y: -scale)

    let fullRect = CGRect(x: 0, y: 0, width: 1024, height: 1024)
    let fg: CGColor

    switch variant {
    case .primary:
        ctx.setFillColor(makeSRGBColor(0.039, 0.039, 0.039)) // #0A0A0A Night Board
        ctx.fill(fullRect)
        fg = makeSRGBColor(1.0, 1.0, 1.0)
    case .dark:
        // Subtle machined charcoal vertical gradient for iOS Dark Home Screen
        let top = makeSRGBColor(0.094, 0.094, 0.102)         // #18181A
        let bottom = makeSRGBColor(0.031, 0.031, 0.035)      // #080809
        let gradient = CGGradient(
            colorsSpace: colorSpace,
            colors: [top, bottom] as CFArray,
            locations: [0.0, 1.0]
        )!
        ctx.drawLinearGradient(
            gradient,
            start: CGPoint(x: 512, y: 0),
            end: CGPoint(x: 512, y: 1024),
            options: []
        )
        fg = makeSRGBColor(0.957, 0.957, 0.957)              // #F4F4F4
    case .tinted:
        // Full-range monochrome luminance for iOS Tinted Home Screen
        ctx.setFillColor(CGColor(gray: 0.0, alpha: 1.0))
        ctx.fill(fullRect)
        fg = CGColor(gray: 1.0, alpha: 1.0)
    }

    // Option A: Machined 5-piece architectural barbell
    // Center shaft
    let barH: CGFloat = 76
    let barY = 512 - barH / 2
    fillRounded(ctx, CGRect(x: 364, y: barY, width: 296, height: barH), r: 8, fill: fg)

    // Primary inner bumper plates
    let bigW: CGFloat = 114
    let bigH: CGFloat = 472
    let bigY = 512 - bigH / 2
    let leftBigX: CGFloat = 258
    let rightBigX: CGFloat = 1024 - leftBigX - bigW // 652

    // Crisp 28px negative-space slit separating inner & outer plates
    let gap: CGFloat = 28

    // Secondary outer plates
    let smW: CGFloat = 86
    let smH: CGFloat = 316
    let smY = 512 - smH / 2
    let leftSmX: CGFloat = leftBigX - gap - smW     // 144
    let rightSmX: CGFloat = rightBigX + bigW + gap  // 794

    // Short machined sleeve caps
    let capW: CGFloat = 42
    let capH: CGFloat = 68
    let capY = 512 - capH / 2
    fillRounded(ctx, CGRect(x: leftSmX - capW + 10, y: capY, width: capW, height: capH), r: 16, fill: fg)
    fillRounded(ctx, CGRect(x: rightSmX + smW - 10, y: capY, width: capW, height: capH), r: 16, fill: fg)

    // Taut architectural bumper plates
    fillRounded(ctx, CGRect(x: leftBigX, y: bigY, width: bigW, height: bigH), r: 22, fill: fg)
    fillRounded(ctx, CGRect(x: rightBigX, y: bigY, width: bigW, height: bigH), r: 22, fill: fg)
    fillRounded(ctx, CGRect(x: leftSmX, y: smY, width: smW, height: smH), r: 18, fill: fg)
    fillRounded(ctx, CGRect(x: rightSmX, y: smY, width: smW, height: smH), r: 18, fill: fg)

    return ctx.makeImage()!
}

func savePNG(_ image: CGImage, to url: URL) {
    let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil)
    precondition(CGImageDestinationFinalize(dest), "Failed to write PNG to \(url.path)")
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: swift make_icon.swift <AppIcon.appiconset dir | output.png> [site-app-icon.png]\n", stderr)
    exit(2)
}

let primaryTarget = URL(fileURLWithPath: CommandLine.arguments[1])
if primaryTarget.pathExtension.lowercased() == "png" {
    savePNG(renderIcon(size: 1024, variant: .primary), to: primaryTarget)
} else {
    try FileManager.default.createDirectory(at: primaryTarget, withIntermediateDirectories: true)
    savePNG(renderIcon(size: 1024, variant: .primary), to: primaryTarget.appendingPathComponent("AppIcon.png"))
    savePNG(renderIcon(size: 1024, variant: .dark), to: primaryTarget.appendingPathComponent("AppIcon-Dark.png"))
    savePNG(renderIcon(size: 1024, variant: .tinted), to: primaryTarget.appendingPathComponent("AppIcon-Tinted.png"))
}

if CommandLine.arguments.count >= 3 {
    let siteTarget = URL(fileURLWithPath: CommandLine.arguments[2])
    savePNG(renderIcon(size: 256, variant: .primary), to: siteTarget)
}
