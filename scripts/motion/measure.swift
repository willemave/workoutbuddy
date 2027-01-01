// macOS build tool. Run from the repository root with the four-panel cards directory.
import CryptoKit
import ImageIO
import Vision

struct Card: Decodable {
    let movement: String
    let sha256: String
}

struct Measurement: Encodable {
    let movement: String
    let range: Double
    let middle: Double
}

enum FitError: Error {
    case invalidCard(String), missingJoint(String, Int), invalidRange(String)
}

typealias Joint = VNHumanBodyPoseObservation.JointName

struct Panel {
    let name: String
    let index: Int
    let pose: VNHumanBodyPoseObservation

    func point(_ joint: Joint) throws -> CGPoint {
        let p = try pose.recognizedPoint(joint)
        guard p.confidence >= 0.1 else { throw FitError.missingJoint(name, index) }
        return p.location
    }

    // Ratios within each panel remove translation and differences in framing.
    func value(for movement: String) throws -> Double {
        let shoulder = try point(.leftShoulder)
        let hip = try point(.leftHip)
        let ankle = try point(.leftAnkle)
        switch movement {
        case "pushUp":
            // Shoulder elevation relative to the body axis, even with an occluded wrist.
            return atan2(shoulder.y - ankle.y, ankle.x - shoulder.x)
        case "row":
            let tilt = atan2(abs(shoulder.x - hip.x), shoulder.y - hip.y)
            guard index == 2 else { return tilt }
            let wrist = try point(.leftWrist)
            return hypot(shoulder.x - wrist.x, shoulder.y - wrist.y) / hypot(shoulder.x - hip.x, shoulder.y - hip.y)
        case "lunge":
            return try abs(ankle.x - point(.rightAnkle).x) / (shoulder.y - hip.y)
        case "chop":
            let wrists = try (point(.leftWrist).y + point(.rightWrist).y) / 2
            return (wrists - shoulder.y) / (shoulder.y - hip.y)
        case "squat", "squatReach":
            let knee = try point(.leftKnee)
            let thigh = hypot(hip.x - knee.x, hip.y - knee.y)
            let shin = hypot(knee.x - ankle.x, knee.y - ankle.y)
            return hypot(hip.x - ankle.x, hip.y - ankle.y) / (thigh + shin)
        default:
            throw FitError.invalidCard(name)
        }
    }
}

func measure(_ name: String, card: Card, directory: URL) throws -> Measurement {
    let data = try Data(contentsOf: directory.appendingPathComponent(name + ".png"))
    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard digest == card.sha256,
          let source = CGImageSourceCreateWithData(data as CFData, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
          image.width == image.height else { throw FitError.invalidCard(name) }
    let width = image.width / 2
    let samples = try (0..<4).map { index -> Double in
        let rect = CGRect(x: index % 2 * width, y: index / 2 * width, width: width, height: width)
        guard let tile = image.cropping(to: rect) else { throw FitError.invalidCard(name) }
        let request = VNDetectHumanBodyPoseRequest()
        request.revision = VNDetectHumanBodyPoseRequestRevision1
        try VNImageRequestHandler(cgImage: tile).perform([request])
        guard let pose = request.results?.first, request.results?.count == 1 else {
            throw FitError.missingJoint(name, index)
        }
        return try Panel(name: name, index: index, pose: pose).value(for: card.movement)
    }
    let first = samples[0], last = samples[3]
    let range: Double
    let middle: Double
    switch card.movement {
    case "pushUp":
        range = (first + last) / 2
        middle = samples[1] - samples[2]
        guard (0.24...0.38).contains(range), (-0.07...0.14).contains(middle) else { throw FitError.invalidRange(name) }
    case "row":
        range = samples[1] - (first + last) / 2
        middle = samples[2]
        guard (0.6...1.4).contains(range), (0.2...0.9).contains(middle) else { throw FitError.invalidRange(name) }
    case "lunge":
        range = (samples[1] + samples[2]) / 2 - first
        middle = last - first
        guard (0.75...1.5).contains(range), (-0.3...0.6).contains(middle) else { throw FitError.invalidRange(name) }
    case "chop":
        range = last - samples[1]
        middle = samples[2] - samples[1]
        guard (1.1...2.0).contains(range), (0.6...1.1).contains(middle / range), first < 0 else {
            throw FitError.invalidRange(name)
        }
    default:
        range = 1 - samples[2] / ((first + last) / 2)
        middle = 1 - samples[1] / ((first + last) / 2)
        guard (0.18...0.55).contains(range), (0.02...0.5).contains(middle) else { throw FitError.invalidRange(name) }
    }
    func quantize(_ value: Double) -> Double { (value * 100).rounded() / 100 }
    return Measurement(movement: card.movement, range: quantize(range), middle: quantize(middle))
}

do {
    guard CommandLine.arguments.count == 2 else { throw FitError.invalidCard("Expected a card directory") }
    let directory = URL(fileURLWithPath: CommandLine.arguments[1])
    let recipes = try Data(contentsOf: URL(fileURLWithPath: "scripts/motion/cards.json"))
    let cards = try JSONDecoder().decode([String: Card].self, from: recipes)
    var output = [String: Measurement]()
    for name in cards.keys.sorted() {
        if let card = cards[name] { output[name] = try measure(name, card: card, directory: directory) }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let url = URL(fileURLWithPath: "scripts/motion/reference/Motions.json")
    try (encoder.encode(output) + Data([10])).write(to: url, options: .atomic)
} catch {
    FileHandle.standardError.write(Data("Motion measurement failed: \(error)\n".utf8))
    exit(1)
}
