import AppKit
import SceneKit

/// Play the finished pack through the app's scene so the reviewer can
/// see the actual contacts with the floor, supports and moving equipment.
@MainActor func contactSheet(
  _ mesh: AthleteMesh, _ motions: [String: ExerciseMotion], ids: ArraySlice<String>, output: URL
) throws {
  let height = 400 * ids.count
  guard let device = MTLCreateSystemDefaultDevice(),
        let page = NSBitmapImageRep(
          bitmapDataPlanes: nil, pixelsWide: 1440, pixelsHigh: height,
          bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
          colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 32),
        let context = NSGraphicsContext(bitmapImageRep: page)
  else { reject("Cannot allocate the Metal preview or contact sheet") }

  let renderer = SCNRenderer(device: device, options: nil)
  let background = NSColor(srgbRed: 0.048, green: 0.048, blue: 0.048, alpha: 1)
  NSGraphicsContext.saveGraphicsState()
  defer { NSGraphicsContext.restoreGraphicsState() }
  NSGraphicsContext.current = context
  background.setFill()
  NSRect(origin: .zero, size: page.size).fill()
  for (index, id) in ids.enumerated() {
    guard let motion = motions[id] else { reject("Missing preview clip \(id)") }
    let studio = AthleteScene.Studio(override: mesh)
    studio.scene.background.contents = background
    renderer.scene = studio.scene
    renderer.pointOfView = studio.camera
    let y = height - 400 * (index + 1)
    id.draw(at: NSPoint(x: 16, y: y + 361), withAttributes: [
      .font: NSFont.monospacedSystemFont(ofSize: 20, weight: .bold),
      .foregroundColor: NSColor.white,
    ])
    for (column, progress) in motion.stops.enumerated() {
      autoreleasepool {
        studio.update(AthleteScene(motion: motion, progress: progress, mirrored: false, orbit: 0, aspect: 1.2))
        SCNTransaction.flush()
        let frame = renderer.snapshot(
          atTime: progress * motion.duration, with: CGSize(width: 720, height: 600),
          antialiasingMode: .multisampling4X)
        let x = 360 * column
        frame.draw(in: NSRect(x: x, y: y + 52, width: 360, height: 300))
        motion.cues[column].draw(in: NSRect(x: x + 16, y: y + 4, width: 328, height: 42), withAttributes: [
          .font: NSFont.systemFont(ofSize: 16, weight: .medium),
          .foregroundColor: NSColor.white,
        ])
      }
    }
  }
  guard let png = page.representation(using: .png, properties: [:]) else { reject("Cannot encode contact sheet") }
  try png.write(to: output, options: .atomic)
}
