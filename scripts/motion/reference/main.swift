// Frozen offline Build 8 reference. Never linked into the app.
import Foundation
import simd

struct Clip: Encodable {
  let id: String
  let cues: [String]
  let stops: [Double]
  let alternating: Bool
  let prop, surface: String
  let matOffset, rearMargin, azimuth: Double
  let frames: [[Double]]
  let mirrored: [[Double]]
}

func sample(_ motion: ExerciseMotion, _ mirror: Bool) -> [[Double]] {
  (0...120).map { frame in
    let pose = motion.pose(at: Double(frame) / 120, mirrored: mirror)
    var points = [pose.pelvis, pose.chest, pose.head]
    for p in pose.sides {
      points += [
        p.hip, p.knee, p.ankle, p.toe, p.shoulder, p.elbow, p.wrist, p.fingers,
        p.shoeAxis ?? .zero, p.gripAxis ?? .zero,
      ]
    }
    points.append(pose.weight ?? .zero)
    let (target, eye) = motion.camera(for: pose, orbit: 0)
    let delta = eye - target
    var values = points.flatMap { [$0.x, $0.y, $0.z] }
    values += [
      Double(target.x), Double(target.y), Double(target.z), Double(hypot(delta.x, delta.z)),
    ]
    return values
  }
}

let clips = ExerciseMotion.library.sorted { $0.key < $1.key }.map { id, motion in
  let v = motion.variant
  let onMat = motion.movement == .pushUp || v?.onMat == true || motion.cardio == .climb
  let margin = motion.movement == .lunge || v == .kneeLunge || v == .curtsy
  let (target, eye) = motion.camera(for: motion.pose(at: 0), orbit: 0)
  let delta = eye - target
  let angle = Double(atan2(delta.x, delta.z)) * 180 / .pi
  var prop = String(describing: v?.load ?? .none)
  if motion.movement == .row { prop = "pair" }
  if motion.movement == .chop { prop = "chopTrace" }
  return Clip(
    id: id, cues: motion.cues, stops: motion.stops, alternating: motion.alternating,
    prop: prop, surface: v == .bench ? "bench" : (onMat ? "mat" : "floor"),
    matOffset: v == .angel || v == .bird ? 0.125 : 0, rearMargin: margin ? 0.52 : 0,
    azimuth: angle.rounded(), frames: sample(motion, false), mirrored: sample(motion, true))
}
FileHandle.standardOutput.write(try JSONEncoder().encode(clips))
