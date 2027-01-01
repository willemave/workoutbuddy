import AVFoundation
import Vision

struct Observation: Encodable {
  let seconds: Double
  let joints: [[Float]]
}

// One complete rep, one visible athlete. Python fits the tracked joints and
// runs the same compiler and Swift rig verification used for authored clips.
func extract() async throws {
  let args = Array(CommandLine.arguments.dropFirst())
  guard let video = args.first else { throw CocoaError(.fileReadNoSuchFile) }
  func seconds(_ flag: String) throws -> Double {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count,
      let time = Double(args[i + 1]), time.isFinite
    else { throw CocoaError(.fileReadCorruptFile) }
    return time
  }
  let start = try seconds("--start")
  let end = try seconds("--end")
  let asset = AVURLAsset(url: URL(fileURLWithPath: video))
  let duration = try await asset.load(.duration)
  guard start >= 0, end - start >= 0.5, end - start <= 30, end <= duration.seconds + 0.001 else {
    throw CocoaError(.fileReadInvalidFileName)
  }
  let generator = AVAssetImageGenerator(asset: asset)
  generator.appliesPreferredTrackTransform = true
  generator.requestedTimeToleranceAfter = .zero
  generator.requestedTimeToleranceBefore = generator.requestedTimeToleranceAfter
  let joints: [VNHumanBodyPose3DObservation.JointName] = [
    .root, .rightHip, .rightKnee, .rightAnkle, .rightShoulder, .rightElbow, .rightWrist,
    .leftHip, .leftKnee, .leftAnkle, .leftShoulder, .leftElbow, .leftWrist,
  ]
  var samples = [Observation]()
  let count = Int(ceil((end - start) * 30))
  for i in 0..<count {
    let time = CMTime(
      seconds: start + (end - start) * Double(i) / Double(count), preferredTimescale: 600)
    let (image, actualTime) = try await generator.image(at: time)
    // Adjacent requests can decode the same source frame, especially below 30 fps.
    if samples.last?.seconds == actualTime.seconds { continue }
    let frame: [[Float]] = try autoreleasepool {
      let request = VNDetectHumanBodyPose3DRequest()
      try VNImageRequestHandler(cgImage: image).perform([request])
      guard let bodies = request.results, bodies.count == 1 else { return [] }
      return try joints.map { name in
        let p = try bodies[0].recognizedPoint(name).position.columns.3
        return [p.x, p.y, p.z]
      }
    }
    samples.append(Observation(seconds: actualTime.seconds, joints: frame))
  }
  let process = Process()
  process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
  let script = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(
    path: "retarget.py")
  process.arguments = ["python3", script.path] + args.dropFirst()
  let pipe = Pipe()
  process.standardInput = pipe
  try process.run()
  try pipe.fileHandleForWriting.write(contentsOf: JSONEncoder().encode(samples))
  try pipe.fileHandleForWriting.close()
  process.waitUntilExit()
  if process.terminationStatus != 0 { exit(1) }
}
do { try await extract() } catch {
  fputs(
    "Video extraction failed: \(error). Supply VIDEO --start SEC --end SEC --id SLUG --output CLIP.json\n",
    stderr)
  exit(1)
}
