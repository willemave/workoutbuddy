import Foundation
import simd

// swiftc compiles just the runtime reader and rig, without SwiftPM resources.
extension Bundle { static var module: Bundle { .main } }

// Optimized Swift drops precondition messages. Report the offending clip
// even when stdout is buffered by the offline build.
func reject(_ reason: String) -> Never {
  FileHandle.standardError.write(Data("Motion validation failed: \(reason)\n".utf8))
  exit(1)
}

func check(_ valid: Bool, _ reason: @autoclosure () -> String) {
  if !valid { reject(reason()) }
}

struct Reference: Decodable {
  let id: String
  let frames, mirrored: [[Double]]
}

func landmarks(_ p: AthletePose) -> [AthletePose.Point] {
  var result = [p.pelvis, p.chest, p.head]
  for limb in p.sides {
    result += [
      limb.hip, limb.knee, limb.ankle, limb.toe, limb.shoulder, limb.elbow,
      limb.wrist, limb.fingers, limb.shoeAxis ?? .zero, limb.gripAxis ?? .zero,
    ]
  }
  return result + [p.weight ?? .zero]
}

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let library = try ExerciseMotion.load(from: dir)
let female = CommandLine.arguments.dropFirst(2).first == "--female"
let arguments = CommandLine.arguments.dropFirst(female ? 3 : 2)
let resource = female ? "AthleteFemale" : "Athlete"
let mesh = try AthleteMesh(
  data: Data(contentsOf: URL(fileURLWithPath: "ios/WorkoutBuddy/Resources/\(resource).bin")))
#if MOTION_REVIEW
if arguments.first == "--sheet", let path = arguments.dropFirst().first {
  try contactSheet(mesh, library, ids: arguments.dropFirst(2), output: URL(fileURLWithPath: path))
  exit(0)
}
#endif
let subset = arguments.first == "--preview"
let requested = arguments.dropFirst(subset ? 1 : 0)
let motions = subset ? library.filter { requested.contains($0.key) } : library
check(!motions.isEmpty && Set(requested).isSubset(of: motions.keys), "Unknown or empty selection")
let baseline = try ExerciseMotion.load(from: dir.appending(path: "original"))
let data = try Data(contentsOf: dir.appending(path: "build8.json"))
let originals = try JSONDecoder().decode([Reference].self, from: data)
check(Set(originals.map(\.id)).count == 64, "Expected 64 reference clips")
var worst = 0.0
var segmentError = 0.0
for original in originals {
  guard let motion = baseline[original.id] else { reject("Missing \(original.id)") }
  for mirror in [false, true] {
    let frames = mirror ? original.mirrored : original.frames
    check(frames.count == 121, "Reference frame count for \(original.id)")
    for (frame, expected) in frames.enumerated() {
      let pose = motion.pose(at: Double(frame) / 120, mirrored: mirror)
      for (i, point) in landmarks(pose).enumerated() {
        let ref = SIMD3(expected[3 * i], expected[3 * i + 1], expected[3 * i + 2])
        worst = max(worst, simd_distance(point, ref))
      }
      if frame < 120 {
        for s in motion.pose(at: (Double(frame) + 0.5) / 120, mirrored: mirror).sides {
          segmentError = max(
            segmentError, abs(simd_distance(s.shoulder, s.elbow) - 0.30),
            abs(simd_distance(s.wrist, s.elbow) - 0.28), abs(simd_distance(s.hip, s.knee) - 0.43),
            abs(simd_distance(s.ankle, s.knee) - 0.43))
        }
      }
    }
  }
}
print("64 × 121 × 2 max error", worst * 1000, "mm, midpoint limb error", segmentError * 1000, "mm")
check(worst < 0.002 && segmentError < 0.002, "Reference error \(worst) m, limb error \(segmentError) m")
for (id, motion) in motions {
  let samples = max(240, Int(ceil(60 * motion.duration)))
  for mirror in [false, true] {
    var previous = [simd_float4x4]()
    for i in 0...120 {
      let bones = AthleteRig.transforms(motion.pose(at: Double(i) / 120, mirrored: mirror))
      for (a, b) in zip(previous, bones) {
        check(abs(simd_dot(simd_quatf(a), simd_quatf(b))) > cos(Float(0.4) / 2),
              "\(id) joint rotation exceeds 0.4 radians at \(i)/120")
      }
      previous = bones
    }
    for i in 0...samples {
      let pose = motion.pose(at: Double(i) / Double(samples), mirrored: mirror)
      let bones = AthleteRig.transforms(pose)
      check(bones.allSatisfy { abs(simd_determinant($0) - 1) < 0.0001 }, "\(id) rig at frame \(i)")
      for limb in pose.sides {
        check(
          max(abs(simd_distance(limb.shoulder, limb.elbow) - 0.30),
              abs(simd_distance(limb.wrist, limb.elbow) - 0.28),
              abs(simd_distance(limb.hip, limb.knee) - 0.43),
              abs(simd_distance(limb.ankle, limb.knee) - 0.43)) < 0.002,
          "\(id) segment length at frame \(i)")
      }
    }
    let start = motion.pose(at: 0, mirrored: mirror)
    let end = motion.pose(at: 1, mirrored: mirror != motion.alternating)
    for (a, b) in zip(landmarks(start), landmarks(end)) {
      check(simd_distance(a, b) < 0.001, "\(id) loop position")
    }
    for (a, b) in zip(AthleteRig.transforms(start), AthleteRig.transforms(end)) {
      check(abs(simd_dot(simd_quatf(a), simd_quatf(b))) > 0.999996, "\(id) loop rotation")
    }
  }
}
// Conservative bounds for the supports and moving weights in AthleteScene.
func equipment(_ motion: ExerciseMotion, _ pose: AthletePose, _ ropes: [BattleRope],
               _ trainer: ExerciseMotion.Suspension?, _ tube: ExerciseMotion.ResistanceTube?,
               _ band: ExerciseMotion.HandBand?) -> [SIMD3<Float>] {
  typealias Point = SIMD3<Float>
  var corners = [Point]()
  func box(_ low: Point, _ high: Point) {
    for x in [low.x, high.x] {
      for y in [low.y, high.y] { corners += [Point(x, y, low.z), Point(x, y, high.z)] }
    }
  }
  // Keep the grip and first metre visible. The free lengths continue off stage.
  for rope in ropes {
    let radius = BattleRope.radius + 0.001
    box(rope.butt - radius, rope.butt + radius)
    for point in rope.path.prefix(13) { box(point - radius, point + radius) }
  }
  if motion.supported { box([pose.railX - 0.166, 0, -0.18], [pose.railX + 0.166, 1.019, 0.48]) }
  if motion.surface == .pullUpBar {
    typealias Bar = ExerciseMotion.PullUpBar
    let side = Bar.halfSpan + Bar.postSize
    box([-side, 0, -Bar.baseDepth / 2], [side, 0.06, Bar.baseDepth / 2])
    box([-side, 0, Bar.postZ - Bar.postSize / 2], [side, Bar.center.y + Bar.postSize / 2, Bar.postSize / 2])
  }
  if motion.prop.usesBall, let center = pose.weight {
    let extent = Point(repeating: ExerciseMotion.medicineBallRadius)
    box(Point(center) - extent, Point(center) + extent)
  }
  if let band {
    let radius = Point(repeating: ExerciseMotion.HandBand.radius)
    for grip in band.grips {
      box(grip.tail - radius, grip.tail + radius)
      box(grip.exit - radius, grip.exit + radius)
    }
  }
  if let tube {
    for end in tube.ends {
      let grip = end.handle
      let radius = Point(repeating: ExerciseMotion.ResistanceTube.radius)
      box(end.exit - radius, end.exit + radius)
      let extent = simd_abs(grip.axis) * 0.077 + Point(repeating: 0.021)
      box(grip.center - extent, grip.center + extent)
      box(grip.fork - 0.01, grip.fork + 0.01)
    }
  }
  if let trainer {
    if motion.prop == .straps {
      box(trainer.anchor - [0.087, 0.012, 0.05], trainer.anchor + [0.087, 0.052, 0.05])
    }
    for handle in trainer.handles {
      let extent = simd_abs(handle.axis) * 0.077 + Point(repeating: 0.021)
      box(handle.center - extent, handle.center + extent)
      if let placement = handle.loopTransform, let loop = trainer.loop {
        // Frame the loops and buckles. The mount is overhead.
        for p in loop.path {
          let q = placement * SIMD4(p, 1)
          let point = Point(q.x, q.y, q.z)
          box(point - 0.017, point + 0.017)
        }
        let buckle = handle.fork + 0.25 * (trainer.junction - handle.fork)
        box(buckle - 0.028, buckle + 0.028)
      }
    }
  }
  if motion.surface == .rower {
    for z in ExerciseMotion.Rower.feet { box([-0.31, 0, z - 0.05], [0.31, 0.068, z + 0.05]) }
    box([-0.145, 0.19, -1.25], [0.145, 0.36, -0.4])
    box([-0.115, 0.205, 0.38], [0.115, 0.805, 1.015])
    box([-0.085, 0.895, 0.32], [0.085, 1.126, 0.63])
    let grip = ExerciseMotion.Rower.handle(pose), limit = Point(0.274, 0.022, 0.022)
    box(grip - limit, grip + limit)
  }
  if motion.surface.usesPedals {
    for z in ExerciseMotion.Bike.feet { box([-0.31, 0, z - 0.05], [0.31, 0.068, z + 0.05]) }
    box([-0.115, 0.08, -0.35], [0.115, 0.95, motion.surface == .airBike ? 0.96 : 0.73])
    box([-0.347, 0.24, 0.175], [0.347, 1.38, 0.74])
  }
  if motion.surface == .wall {
    let size = motion.wallSize, z = ExerciseMotion.wallZ
    box([-size.x / 2, 0, z - 0.018], [size.x / 2, size.y, z + 0.032])
  }
  if let back = motion.surface.chairBack {
    box(back.center - back.size / 2, back.center + back.size / 2)
  }
  if let size = motion.surface.platformSize {
    box([-size.x / 2, 0, -size.z / 2], [size.x / 2, size.y, size.z / 2])
  }
  if motion.surface == .crossBench {
    let flat = ExerciseMotion.Bench.flat
    for foot in flat.feet {
      let base = Point(foot.z - flat.back.center.z, 0, 0)
      box(base - [0.038, 0, 0.21], base + [0.038, 0.062, 0.21])
    }
  }
  if let bench = motion.bench {
    for foot in bench.feet { box(foot - [0.21, 0, 0.038], foot + [0.21, 0.062, 0.038]) }
    if let bar = bench.bar {
      let extent = Point(bar.halfSpan, bar.rollerRadius, bar.rollerRadius)
      box(bar.center - extent, bar.center + extent)
    }
    for pad in bench.pads {
      for x: Float in [-0.5, 0.5] {
        for y: Float in [-0.5, 0.5] {
          for z: Float in [-0.5, 0.5] {
            corners.append(pad.center + pad.rotation.act(pad.size * [x, y, z]))
          }
        }
      }
    }
  }
  for bell in motion.kettlebells(for: pose) {
    let shape = motion.bellShape
    let center = bell * SIMD4(shape.center, 1)
    let body = Point(center.x, center.y, center.z)
    let radius = shape.radii.max()
    box(body - radius, body + radius)
    let grip = ExerciseMotion.Kettlebell.handleRadius
    for point in shape.handle {
      let end = bell * SIMD4(point, 1)
      let tip = Point(end.x, end.y, end.z)
      box(tip - grip, tip + grip)
    }
  }
  for bar in motion.barTransforms(for: pose) {
    let shape = motion.barShape
    let direction = Point(bar[1].x, bar[1].y, bar[1].z)
    let grip = Point(bar[3].x, bar[3].y, bar[3].z)
    let radial = simd_max(.zero, Point(repeating: 1) - direction * direction).squareRoot()
    let extent = simd_abs(direction) * (shape.depth / 2 + 0.005) + radial * shape.radius
    for sign: Float in [-1, 1] {
      let center = grip + direction * (sign * shape.plateCenter)
      box(center - extent, center + extent)
      if motion.prop == .barbell {
        let tip = grip + direction * (sign * ExerciseMotion.BarShape.sleeveEnd)
        let rim = radial * ExerciseMotion.BarShape.sleeveRadius
        box(tip - rim, tip + rim)
      }
    }
  }
  return corners
}

func clearsPad(_ pad: ExerciseMotion.BenchPad, rim: SIMD3<Float>, axis: SIMD3<Float>,
               shape: ExerciseMotion.BarShape) -> Bool {
  let inner = shape.halfGrip, outer = inner + shape.depth
  return [-outer, -inner, inner, outer].allSatisfy { offset in
    let vertex = pad.rotation.inverse.act(rim + axis * offset - pad.center)
    return pad.rimClearance(vertex) >= 0
  }
}

func validateBall(_ motion: ExerciseMotion, _ pose: AthletePose, _ rig: [simd_float4x4],
                  _ skin: [SIMD3<Float>], _ frame: Int) {
  guard let center = pose.weight else { reject("\(motion.id) missing ball at frame \(frame)") }
  let point = SIMD3<Float>(center)
  let radius = ExerciseMotion.medicineBallRadius
  check(point.y >= radius, "\(motion.id) ball below floor at frame \(frame)")
  let grips = [13, 22].map { palm in
    let towardHeel: Float = palm == 13 ? 0.0075 : -0.0075
    let contact = rig[palm] * SIMD4(towardHeel, -0.1472, -0.0046, 1)
    return simd_distance(contact, SIMD4(point, 1)) <= 0.0005
  }
  if motion.prop == .freeMedicineBall {
    check(point.z + radius <= ExerciseMotion.wallZ + 0.00001, "\(motion.id) ball through wall at frame \(frame)")
  }
  if motion.prop == .freeMedicineBall || motion.prop == .slamBall {
    check(grips[0] == grips[1], "\(motion.id) uneven release at frame \(frame)")
    if frame == 0 { check(grips[0], "\(motion.id) throw must start in the hands") }
  } else if motion.prop == .rollingBall {
    check(abs(point.y - radius) < 0.00001, "\(motion.id) rolling ball left mat at frame \(frame)")
    check(handVertices.contains { group in group.contains { skin[$0].y < 0.002 } },
          "\(motion.id) both hands off mat at frame \(frame)")
  } else if motion.prop == .medicineBall {
    check(grips.allSatisfy { $0 }, "\(motion.id) palm left ball at frame \(frame)")
  }
  check(skin.allSatisfy { simd_distance_squared(point, $0) >= (radius - 0.0002) * (radius - 0.0002) },
        "\(motion.id) ball intersects body at frame \(frame)")
}

func validateBells(_ motion: ExerciseMotion, _ pose: AthletePose, _ skin: [SIMD3<Float>], _ frame: Int) {
  let bells = motion.kettlebells(for: pose)
  let shape = motion.bellShape
  if motion.prop == .turnover || motion.prop == .swing || motion.prop == .horns {
    guard let target = pose.weight, let bell = bells.first else {
      reject("\(motion.id) missing bell at frame \(frame)")
    }
    if motion.prop == .horns {
      for (index, side) in pose.sides.enumerated() {
        var grip = ExerciseMotion.Kettlebell.hornGrip
        if index == 0 { grip.x = -grip.x }
        check(simd_distance(bell * SIMD4(grip, 1), SIMD4(SIMD3<Float>(side.fingers), 1)) < 0.001,
              "\(motion.id) hand off the horn at frame \(frame)")
      }
    }
    let center = bell * SIMD4(shape.center, 1)
    check(simd_distance(center, SIMD4(SIMD3<Float>(target), 1)) < 0.001,
          "\(motion.id) bell separated from handle at frame \(frame)")
  }
  for bell in bells {
    let inverse = bell.inverse
    for point in skin {
      let local = inverse * SIMD4(point, 1)
      let scaled = (SIMD3(local.x, local.y, local.z) - shape.center) / shape.radii
      check(simd_length_squared(scaled) >= 0.99 * 0.99, "\(motion.id) inside bell at frame \(frame)")
    }
  }
}

func validatePlates(_ motion: ExerciseMotion, _ pose: AthletePose, _ skin: [SIMD3<Float>], _ frame: Int) {
  let shape = motion.barShape
  let bars = motion.barTransforms(for: pose)
  if motion.prop == .barbell || motion.prop == .freeDumbbell || motion.prop.restsOnHips {
    check(bars.count == 1, "\(motion.id) missing bar at frame \(frame)")
  }
  for bar in bars {
    let center = SIMD3<Float>(bar[3].x, bar[3].y, bar[3].z)
    let axes = simd_float3x3(simd_quatf(bar))
    let step = 2 * Float.pi / Float(shape.facets)
    if motion.prop == .freeDumbbell {
      let carriers = pose.sides.count { $0.hand == .handle }
      check(carriers <= 1, "\(motion.id) ambiguous grip at frame \(frame)")
      if carriers == 0 {
        guard let rest = motion.pose(at: 0).weight else { reject("\(motion.id) missing resting weight") }
        check(simd_distance(SIMD3<Float>(rest), center) < 0.0001 && abs(center.y - shape.halfHeight) < 0.0001,
              "\(motion.id) released dumbbell moved at frame \(frame)")
      }
    }
    if motion.prop == .barbell {
      typealias Bar = ExerciseMotion.BarShape
      for hand in pose.sides {
        let offset = SIMD3<Float>(hand.fingers) - center
        guard let axis = hand.gripAxis else { reject("\(motion.id) missing grip at frame \(frame)") }
        let direction = simd_normalize(SIMD3<Float>(axis))
        check(simd_length(simd_cross(offset, axes[1])) < 0.001 &&
              abs(simd_dot(direction, axes[1])) > 0.999 && simd_length(offset) < Bar.collar - 0.055,
              "\(motion.id) hand off shaft at frame \(frame)")
      }
      check(center.y - abs(axes[1].y) * Bar.sleeveEnd >= Bar.sleeveRadius,
            "\(motion.id) sleeve below ground at frame \(frame)")
    }
    // The plate mesh has a flat perpendicular to local Z. Opposite
    // flats share a normal up to sign.
    let normals = (0..<(shape.facets / 2)).map { side in
      axes[0] * sin(Float(side) * step) + axes[2] * cos(Float(side) * step)
    }
    for point in skin {
      let delta = point - center
      let along = abs(simd_dot(delta, axes[1]))
      if motion.prop == .freeDumbbell, along < shape.halfGrip {
        // Allow 1 mm of pad compression on the 34 mm grip.
        let radius: Float = along < shape.halfGrip - 0.003 ? 0.016 : 0.025
        check(simd_length_squared(simd_cross(delta, axes[1])) >= radius * radius,
              "\(motion.id) hand inside dumbbell grip at frame \(frame)")
      }
      if motion.prop == .barbell, along < ExerciseMotion.BarShape.sleeveEnd {
        typealias Bar = ExerciseMotion.BarShape
        let radius = along < Bar.collar ? Bar.shaftRadius : Bar.sleeveRadius
        check(simd_length_squared(simd_cross(delta, axes[1])) >= radius * radius,
              "\(motion.id) inside shaft at frame \(frame)")
      }
      guard along > shape.halfGrip, along < shape.halfGrip + shape.depth else { continue }
      check(normals.contains { abs(simd_dot(delta, $0)) >= shape.halfHeight },
            "\(motion.id) inside plate at frame \(frame)")
    }
    for side in 0..<shape.facets {
      let angle = (Float(side) + 0.5) * step
      let rim = center + (axes[0] * sin(angle) + axes[2] * cos(angle)) * shape.radius
      let height = rim.y - abs(axes[1].y) * (shape.halfGrip + shape.depth)
      check(height >= -0.001, "\(motion.id) plate below ground at frame \(frame)")
      for pad in motion.bench?.pads ?? [] {
        check(clearsPad(pad, rim: rim, axis: axes[1], shape: shape),
              "\(motion.id) plate inside pad at frame \(frame)")
      }
    }
  }
}

func validatePad(_ pad: ExerciseMotion.BenchPad, _ skin: [SIMD3<Float>], _ motion: ExerciseMotion, _ frame: Int) {
  let id = motion.id
  // Ignore the rounded rim and measure against the flat top in pad space.
  let local = simd_float3x3(pad.rotation).transpose
  let half = pad.size / 2
  let flat = half - ExerciseMotion.BenchPad.cornerRadius
  var gap = Float.infinity
  var head = Float.infinity
  var back = Float.infinity
  var chest = SIMD2<Float>(repeating: .infinity)
  var thigh = Float.infinity
  for point in skin {
    let p = local * (point - pad.center)
    if abs(p.x) < flat.x, abs(p.z) < flat.z, p.y > -half.y {
      gap = min(gap, p.y - half.y)
      if p.z < -0.23 { head = min(head, p.y - half.y) }
      if abs(p.z) < 0.13 { back = min(back, p.y - half.y) }
      if p.z > 0.4, abs(p.x) > 0.02 {
        let side = p.x < 0 ? 0 : 1
        chest[side] = min(chest[side], p.y - half.y)
      }
      if p.z < -0.15 { thigh = min(thigh, p.y - half.y) }
    }
  }
  check((-0.0001...0.002).contains(gap), "\(id) pad clearance \(gap) at frame \(frame)")
  // The reclined backrest must support both the head and the upper back.
  if motion.surface == .reclined && pad.slope < 0 {
    check(head < 0.002 && back < 0.002, "\(id) head \(head), back \(back) off incline at frame \(frame)")
  }
  if motion.surface == .sealBench || motion.surface == .declineBench {
    check(max(chest.max(), thigh) < 0.002, "\(id) chest \(chest), thigh \(thigh) off bench at frame \(frame)")
  }
}

func validateCradle(_ loop: ExerciseMotion.StrapLoop, _ placement: simd_float4x4, _ pull: SIMD3<Float>,
                    _ skin: [SIMD3<Float>], _ side: Int, _ id: String, _ frame: Int) {
  let local = placement.inverse
  let line = local * SIMD4(simd_normalize(pull), 0)
  let aligned = switch loop {
  case .heel: line.z > 0.995
  case .instep: line.z < -0.84 && line.y < 0
  case .rearInstep: line.z < -0.08 && line.y < -0.05
  case .palm: line.y > 0
  }
  check(aligned, "\(id) strap on wrong side of cradle at frame \(frame)")
  var strap = Float.infinity, bar = Float.infinity
  let path = loop.path
  let middle = path[path.count / 2], edge = loop.across
  for vertex in (loop == .palm ? handVertices : shoeVertices)[side] {
    let p = local * SIMD4(skin[vertex], 1)
    let r = simd_length(SIMD2(p.y - loop.grip.y, p.z - loop.grip.z))
    bar = min(bar, r - ExerciseMotion.Suspension.handleRadius)
    switch loop {
    case .heel:
      if abs(p.x) < 0.01 && abs(p.y - middle.y) < 0.016 { strap = min(strap, p.z - middle.z) }
    case .instep, .rearInstep:
      if abs(p.x) < 0.01 && abs(p.z - middle.z) < 0.016 {
        strap = min(strap, middle.y - p.y + (p.z - middle.z) * edge.y)
      }
    case .palm:
      guard abs(p.z - middle.z) < 0.016 else { continue }
      // The palm presses on the curved fabric. The thumb and knuckles
      // must also clear the sides of the same strip.
      guard let j = path.indices.dropFirst().first(where: { path[$0].x >= p.x }),
            path[j - 1].x <= p.x else { reject("\(id) hand outside loop at frame \(frame)") }
      let a = path[j - 1], b = path[j]
      strap = min(strap, p.y - a.y - (b.y - a.y) * (p.x - a.x) / (b.x - a.x))
    }
  }
  let gripClear = loop == .palm ? bar > 0 : (0...0.002).contains(bar)
  check((0...0.002).contains(strap) && gripClear,
        "\(id) loop \(strap), grip \(bar) off cradle at frame \(frame)")
}

func validateStraps(_ id: String, _ pose: AthletePose, _ start: ExerciseMotion.Suspension,
                    _ trainer: ExerciseMotion.Suspension, _ skin: [SIMD3<Float>], _ frame: Int) {
  let length = simd_distance(start.junction, start.handles[0].center)
  check(start.anchor == trainer.anchor, "\(id) moving anchor at frame \(frame)")
  for (index, handle) in trainer.handles.enumerated() {
    let pull = trainer.junction - handle.center
    check(abs(simd_length(pull) - length) < 0.001, "\(id) strap length at frame \(frame)")
    if let placement = handle.loopTransform, let loop = trainer.loop {
      check(abs(simd_dot(simd_normalize(pull), handle.axis)) < 0.002,
            "\(id) cradle turned into the line of pull at frame \(frame)")
      validateCradle(loop, placement, pull, skin, index, id, frame)
    } else {
      validateHandle(handle, pose.sides[index], skin, id, frame)
    }
  }
}

func validateCord(from start: SIMD3<Float>, to end: SIMD3<Float>, radius: Float,
                  skin: [SIMD3<Float>], _ detail: @autoclosure () -> String) {
  let delta = end - start
  let inverse = 1 / simd_length_squared(delta)
  let midpoint = (start + end) / 2
  let reach = 0.5 * simd_length(delta) + radius
  let through = skin.contains { point in
    if simd_distance_squared(point, midpoint) > reach * reach { return false }
    let offset = point - start
    let ratio = simd_clamp(simd_dot(offset, delta) * inverse, 0, 1)
    return simd_length_squared(offset - ratio * delta) < radius * radius
  }
  check(!through, detail())
}

func validateHandBand(_ band: ExerciseMotion.HandBand, _ pose: AthletePose, _ skin: [SIMD3<Float>],
                      _ id: String, _ frame: Int) {
  typealias Band = ExerciseMotion.HandBand
  check(band.grips[1].exit.x > band.grips[0].exit.x, "\(id) crossed grips at frame \(frame)")
  let local = band.basis.transpose
  let extent = SIMD3(band.span, Band.width, Band.thickness) / 2
  let intersects = skin.contains { (simd_abs(local * ($0 - band.center)) - extent).max() < 0 }
  check(!intersects, "\(id) resistance band intersects body at frame \(frame)")
  for (i, grip) in band.grips.enumerated() {
    validateCord(from: grip.tail, to: grip.exit, radius: Band.radius, skin: skin,
                 "\(id) folded band intersects hand at frame \(frame)")
    let axis = simd_normalize(grip.exit - grip.tail)
    let contact = handVertices[i].contains { n in
      let offset = skin[n] - SIMD3<Float>(pose.sides[i].fingers)
      return abs(simd_dot(offset, axis)) < 0.04 && simd_length(simd_cross(offset, axis)) < Band.radius + 0.002
    }
    check(contact, "\(id) released band at frame \(frame)")
  }
}

func validateJumpRope(_ motion: ExerciseMotion, _ pose: AthletePose, _ skin: [SIMD3<Float>],
                      _ id: String, _ frame: Int) -> [SIMD3<Float>] {
  typealias Rope = ExerciseMotion.JumpRope
  guard let transform = motion.jumpRopeTransform(for: pose) else {
    reject("\(id) missing rope direction at frame \(frame)")
  }
  let center = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
  let half = SIMD3<Float>(Rope.halfGrip, 0, 0)
  for (sign, hand) in zip([-1.0, 1.0], pose.sides) {
    let grip = center + SIMD3<Float>(Float(sign) * Rope.gripX, 0, 0)
    check(simd_distance(grip, SIMD3<Float>(hand.fingers)) < 0.001 && sign * (hand.gripAxis?.x ?? 0) > 0.999,
          "\(id) misaligned jump rope handle at frame \(frame)")
    validateCord(from: grip - half, to: grip + half, radius: Rope.gripRadius,
                 skin: skin, "\(id) through jump rope handle at frame \(frame)")
    check(skin.contains { abs($0.x - grip.x) < 0.04
      && simd_length(SIMD2($0.y - grip.y, $0.z - grip.z)) < Rope.gripRadius + 0.002 },
          "\(id) misses jump rope handle at frame \(frame)")
  }
  let path = Rope.path.map { point in
    let p = transform * SIMD4(point, 1)
    return SIMD3(p.x, p.y, p.z)
  }
  check(path.allSatisfy { $0.y >= Rope.radius }, "\(id) rope below floor at frame \(frame)")
  // Only vertices in the cord's plane can touch any segment.
  let normal = SIMD3<Float>(0, transform.columns.2.y, transform.columns.2.z)
  let nearby = skin.filter { abs(simd_dot($0 - center, normal)) <= Rope.radius }
  for (a, b) in zip(path, path.dropFirst()) {
    validateCord(from: a, to: b, radius: Rope.radius, skin: nearby, "\(id) rope through body at frame \(frame)")
  }
  return path
}

func validatePullUpBar(_ pose: AthletePose, _ start: AthletePose, _ skin: [SIMD3<Float>], _ id: String, _ frame: Int) {
  typealias Bar = ExerciseMotion.PullUpBar
  let span = SIMD3<Float>(Bar.halfSpan, 0, 0)
  validateCord(from: Bar.center - span, to: Bar.center + span, radius: Bar.radius,
               skin: skin, "\(id) through pull-up bar at frame \(frame)")
  check(skin.allSatisfy { abs($0.x) < Bar.halfSpan - 0.03 && $0.y > 0 },
        "\(id) hits frame or floor at frame \(frame)")
  for (hand, fixed) in zip(pose.sides, start.sides) {
    let grip = SIMD3<Float>(hand.fingers)
    let center = SIMD3(grip.x, Bar.center.y, Bar.center.z)
    check(simd_distance(grip, center) < 0.001 && simd_distance(hand.fingers, fixed.fingers) < 0.001
          && abs(hand.gripAxis?.x ?? 0) > 0.999, "\(id) moving pull-up grip at frame \(frame)")
    check(skin.contains { abs($0.x - grip.x) < 0.04 && simd_length(SIMD2($0.y - center.y, $0.z)) < Bar.radius + 0.002 },
          "\(id) misses pull-up bar at frame \(frame)")
  }
}

func validateBoard(_ bar: ExerciseMotion.Bench.FootBar, _ skin: [SIMD3<Float>],
                   _ pose: AthletePose, _ id: String, _ frame: Int) {
  // Heels alone can satisfy the pad clearance check while the torso floats.
  let pad = ExerciseMotion.Bench.board.back
  let local = simd_float3x3(pad.rotation).transpose
  let supported = backVertices.contains { i in
    abs(pad.rimClearance(local * (skin[i] - pad.center))) < 0.002
  }
  check(supported, "\(id) back and hips off the board at frame \(frame)")
  let span = SIMD3<Float>(bar.halfSpan, 0, 0)
  validateCord(from: bar.center - span, to: bar.center + span, radius: bar.gripRadius,
               skin: skin, "\(id) intersects the axle at frame \(frame)")
  validateCord(from: bar.base, to: bar.center, radius: bar.gripRadius,
               skin: skin, "\(id) intersects the support post at frame \(frame)")
  check(!skin.contains { bar.rollerGap($0) < 0 }, "\(id) intersects an ankle roller at frame \(frame)")
  for (i, limb) in pose.sides.enumerated() {
    if pose.surface == .feetUpBoard {
      check(shoeVertices[i].contains { bar.rollerGap(skin[$0]) < 0.002 },
            "\(id) lost ankle support at frame \(frame)")
    } else {
      let grip = SIMD3<Float>(limb.fingers) - bar.center
      let across = abs(grip.x)
      check(across > bar.rollerHalfSpan + 0.05 && across < bar.halfSpan - 0.05
            && simd_length(SIMD2(grip.y, grip.z)) < 0.001 && abs(limb.gripAxis?.x ?? 0) > 0.999,
            "\(id) lost the board grip at frame \(frame)")
    }
  }
}

func validateHandle(_ grip: ExerciseMotion.Suspension.Handle, _ hand: AthletePose.Side,
                    _ skin: [SIMD3<Float>], _ id: String, _ frame: Int) {
  typealias Handle = ExerciseMotion.Suspension.Handle
  let pull = simd_normalize(grip.fork - grip.center)
  check(abs(simd_dot(pull, grip.axis)) < 0.002, "\(id) handle turned into the line of pull at frame \(frame)")
  let wrist = simd_normalize(SIMD3<Float>(hand.fingers - hand.wrist))
  check(abs(simd_dot(wrist, grip.axis)) < sin(Float.pi / 9), "\(id) wrist tilted over 20 degrees at frame \(frame)")
  for side: Float in [-1, 1] {
    let end = grip.center + side * Handle.halfWidth * grip.axis
    let joint = end + Handle.cuffLength * pull
    validateCord(from: end, to: joint, radius: Handle.cordRadius,
                 skin: skin, "\(id) grip cuff intersects body at frame \(frame)")
    validateCord(from: joint, to: grip.fork, radius: Handle.cordRadius,
                 skin: skin, "\(id) handle strap intersects body at frame \(frame)")
  }
}

func validateTube(_ tube: ExerciseMotion.ResistanceTube, initial: ExerciseMotion.ResistanceTube,
                  pose: AthletePose, skin: [SIMD3<Float>], id: String, frame: Int) {
  typealias Tube = ExerciseMotion.ResistanceTube
  for (i, end) in tube.ends.enumerated() {
    let foot = tube.floorSpan == nil ? 0 : i
    let edge = end.exit + Tube.bendLength * end.inward
    let pinned = shoeVertices[foot].contains { n in
      skin[n].y < 0.002 && simd_distance(skin[n], edge) < 0.012
    }
    check(pinned && simd_distance(initial.ends[i].exit, end.exit) < 0.001,
          "\(id) shoe released the tube at frame \(frame)")
    let grip = end.handle
    validateHandle(grip, pose.sides[i], skin, id, frame)
    let pull = simd_normalize(grip.fork - grip.center)
    let tip = grip.fork + Tube.connectorLength * pull
    check(simd_dot(end.exit - tip, pull) > 0, "\(id) folded tube connector at frame \(frame)")
    validateCord(from: grip.fork, to: tip, radius: Tube.connectorRadius,
                 skin: skin, "\(id) tube connector intersects body at frame \(frame)")
    validateCord(from: tip, to: end.exit, radius: Tube.radius,
                 skin: skin, "\(id) resistance tube intersects body at frame \(frame)")
  }
}

func validateRopes(_ ropes: [BattleRope], _ skin: [SIMD3<Float>], _ id: String, _ frame: Int) {
  check(ropes.count == 2, "\(id) missing grip or post at frame \(frame)")
  let radius = BattleRope.radius
  check(simd_distance(ropes[0].hand, ropes[1].hand) > 0.12,
        "\(id) fists intersect at frame \(frame)")
  for (left, right) in zip(ropes[0].path, ropes[1].path) {
    check(simd_distance(left, right) >= 2 * radius, "\(id) rope strands overlap at frame \(frame)")
  }
  // The post is off stage. Only segments within reach can touch the body.
  let front = skin.lazy.map { $0.z }.max() ?? 0
  let rear = skin.lazy.map { $0.z }.min() ?? 0
  for rope in ropes {
    check(rope.butt.y >= radius && rope.path[BattleRope.segments].y <= radius + 0.001,
          "\(id) grip below floor or tail airborne at frame \(frame)")
    for (a, b) in zip(rope.path, rope.path.dropFirst()) {
      check(a.y >= radius - 0.0001 && abs(simd_distance(a, b) - BattleRope.spacing) < 0.0001,
            "\(id) rope length or floor contact at frame \(frame)")
      if min(a.z, b.z) > front + radius || max(a.z, b.z) < rear - radius { continue }
      validateCord(from: a, to: b, radius: radius, skin: skin, "\(id) rope intersects body at frame \(frame)")
    }
  }
}

func validateRower(_ pose: AthletePose, _ skin: [SIMD3<Float>], _ frame: Int) {
  typealias Rower = ExerciseMotion.Rower
  var gaps = SIMD3<Float>(repeating: .infinity)
  for p in skin {
    if abs(p.z - Float(pose.pelvis.z)) < 0.10 && abs(p.x) < 0.134 {
      gaps.x = min(gaps.x, p.y - Rower.seatHeight)
    }
    let offset = SIMD3(abs(p.x), p.y, p.z) - Rower.foot
    if abs(offset.x) < 0.062 && (-0.231...0.08).contains(offset.z * Rower.normal.y - offset.y * Rower.normal.z) {
      let foot = p.x < 0 ? 1 : 2
      gaps[foot] = min(gaps[foot], simd_dot(offset, Rower.normal))
    }
  }
  check(gaps.min() >= -0.0001 && gaps.max() < 0.002, "rowing seat and stretcher clearance \(gaps) at frame \(frame)")
}

func validateBike(_ pose: AthletePose, _ skin: [SIMD3<Float>], _ id: String, _ frame: Int, _ phase: Double) {
  typealias Bike = ExerciseMotion.Bike
  let pedals = pose.sides.map(Bike.Pedal.init)
  var gaps = SIMD3<Float>(repeating: .infinity)
  for p in skin {
    let offset = (p - Bike.saddle) / Bike.padding
    let radius = offset.x * offset.x + offset.z * offset.z
    if radius < 1 {
      gaps.x = min(gaps.x, (offset.y - sqrt(1 - radius)) * Bike.padding.y)
    }
    let index = p.x < 0 ? 0 : 1
    let pedal = pedals[index]
    let d = p - pedal.center
    if abs(d.x) < 0.047 && abs(d.z * pedal.normal.y - d.y * pedal.normal.z) < 0.042 {
      gaps[index + 1] = min(gaps[index + 1], simd_dot(d, pedal.normal) - 0.0125)
    }
  }
  check(gaps.min() >= -0.0001 && max(gaps.y, gaps.z) < 0.002, "\(id) pedal or saddle contact \(gaps) at frame \(frame)")
  let fromRest = min(phase, 1 - phase)
  if id != "air-bike-stand-up-sit-down" || fromRest <= 0.14 {
    check(gaps.x < 0.002, "\(id) off saddle at frame \(frame)")
  } else if fromRest >= 0.28 {
    check(gaps.x > 0.04 && pose.pelvis.y > 1.11, "\(id) still seated at frame \(frame)")
  }
}

// Check the skinned surface, including the opposite side and transitions.
let vertices = mesh.vertices.withUnsafeBytes { raw in
  stride(from: 0, to: raw.count, by: 12).map { offset in
    SIMD3<Float>(
      raw.load(fromByteOffset: offset, as: Float.self),
      raw.load(fromByteOffset: offset + 4, as: Float.self),
      raw.load(fromByteOffset: offset + 8, as: Float.self))
  }
}
let bones = mesh.bones.withUnsafeBytes { Array($0.bindMemory(to: SIMD4<UInt16>.self)) }
let weights = mesh.weights.withUnsafeBytes { Array($0.bindMemory(to: SIMD4<Float>.self)) }
let indices = mesh.indices.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map(Int.init) }
let edges = indices.indices.compactMap { i -> (Int, Int, Float)? in
  let a = indices[i]
  let b = indices[i % 3 == 2 ? i - 2 : i + 1]
  // Closed shells have one edge in each direction.
  return a < b ? (a, b, 1 / simd_distance(vertices[a], vertices[b])) : nil
}
// An arc can fit both thighs and still send the straight span through one
// of them. Intersect each cross-band line with the deformed leg triangles.
let legTriangles = stride(from: 0, to: indices.count, by: 3).filter {
  (0.12...0.92).contains(vertices[indices[$0]].y)
}

func checkBandSpan(_ start: SIMD3<Float>, _ end: SIMD3<Float>, _ skin: [SIMD3<Float>], _ id: String, _ sample: Int) {
  let direction = end - start
  for i in legTriangles {
    let a = skin[indices[i]]
    let ab = skin[indices[i + 1]] - a
    let ac = skin[indices[i + 2]] - a
    let normal = simd_cross(ab, ac)
    let from = simd_dot(normal, start - a)
    let to = simd_dot(normal, end - a)
    guard (from < 0) != (to < 0) else { continue }
    let hit = start - a + direction * (from / (from - to))
    let u = simd_dot(normal, simd_cross(hit, ac))
    let v = simd_dot(normal, simd_cross(ab, hit))
    let inside = u >= 0 && v >= 0 && u + v <= simd_length_squared(normal)
    check(!inside, "\(id) band span intersects leg at frame \(sample)")
  }
}

// Intersect the actual leg edges with each band section in its local
// coordinates. A unit circle follows the outside of each leg here.
let thighEdges = edges.filter { (0.55...0.70).contains(vertices[$0.0].y) }
let calfEdges = edges.filter { (0.33...0.44).contains(vertices[$0.0].y) }
let ankleEdges = edges.filter { (0.13...0.19).contains(vertices[$0.0].y) }

func validateBand(_ placement: LegBand, _ rig: [simd_float4x4], _ skin: [SIMD3<Float>],
                  _ id: String, _ sample: Int) -> [SIMD3<Float>] {
  let area = switch placement {
  case .thigh: thighEdges
  case .calf: calfEdges
  case .ankle: ankleEdges
  }
  let frames = placement.transforms(rig)
  let points = LegBand.points(frames)
  for row in stride(from: 0, to: points.count, by: LegBand.columns) {
    checkBandSpan(points[row], points[row + LegBand.columns - 1], skin, id, sample)
    checkBandSpan(points[row + LegBand.steps], points[row + LegBand.steps + 1], skin, id, sample)
  }
  check(points.allSatisfy { $0.y >= 0 }, "\(id) band under floor at frame \(sample)")
  for (index, frame) in frames.enumerated() {
    let local = frame.inverse
    let sign: Float = index.isMultiple(of: 2) ? 1 : -1
    var contacts = 0
    for (a, b, _) in area where sign * vertices[a].x > 0 {
      let start = local * SIMD4(skin[a], 1)
      let end = local * SIMD4(skin[b], 1)
      guard (start.y >= 0) != (end.y >= 0) else { continue }
      let point = start + (start.y / (start.y - end.y)) * (end - start)
      guard sign * point.x > 0 else { continue }
      let radius = simd_length(SIMD2(point.x, point.z))
      check((0.92...1).contains(radius), "\(id) band fit \(radius) at frame \(sample), section \(index)")
      contacts += 1
    }
    check(contacts > 0, "\(id) missing leg at frame \(sample), section \(index)")
  }
  return points
}

// A valid skeleton can still pinch an elbow or knee flat under linear blending.
// Measure opposed vertices around the cross section at each joint line.
var widthSamples = [(Int, Int, Float)]()
var creaseSamples = [(Int, Int, [Int])]()
for (_, joint, axis) in AthleteRig.hinges {
  let pivot = AthleteRig.bind[joint]
  let region = vertices.indices.filter {
    vertices[$0].x * pivot.x > 0 && abs(vertices[$0][axis] - pivot[axis]) < 0.14
  }
  let ring = region.filter { abs(vertices[$0][axis] - pivot[axis]) < 0.001 }
  check(ring.count >= 16, "Insufficient samples around elbow or knee")
  for a in ring {
    let distance = { (b: Int) in simd_distance(vertices[a], vertices[b]) }
    if let b = ring.max(by: { distance($0) < distance($1) }) {
      widthSamples.append((a, b, 1 / distance(b)))
    }
  }
  creaseSamples.append((joint, axis, region.filter { abs(vertices[$0][axis] - pivot[axis]) > 0.005 }))
}
let shoeVertices = [-1, 1].map { sign in
  vertices.indices.filter { vertices[$0].y < 0.112 && Float(sign) * vertices[$0].x > 0 }
}
let handVertices = [-1, 1].map { sign in
  vertices.indices.filter { Float(sign) * vertices[$0].x > 0.765 }
}
let backVertices = vertices.indices.filter {
  let v = vertices[$0]
  return (0.76...1.50).contains(v.y) && abs(v.x) < 0.18 && v.z < -0.035
}
let shoulderBlades = [-1, 1].map { sign in
  backVertices.filter { i in
    let p = vertices[i]
    return p.y >= 1.20 && p.z < -0.045 && Float(sign) * p.x > 0.02
  }
}
let forearms = [-1, 1].map { sign in
  vertices.indices.filter { (0.485...0.625).contains(Float(sign) * vertices[$0].x) }
}
let neckline = vertices.indices.filter { (1.32...1.54).contains(vertices[$0].y) && abs(vertices[$0].x) < 0.225 }
let diameters = widthSamples
let creases = creaseSamples
let mat = ExerciseMotion.matSize

func measure(_ id: String, _ motion: ExerciseMotion) -> [SIMD2<Float>] {
  check(motion.rigVersion == mesh.rigVersion, "Mismatched athlete mesh for \(id)")
  if motion.prop == .freeMedicineBall {
    guard let impact = motion.wallTarget else { reject("\(id) throw needs a wall") }
    let rim = ExerciseMotion.targetRadius
    check(abs(impact.z + ExerciseMotion.medicineBallRadius - ExerciseMotion.wallZ) < 0.0001 &&
          abs(impact.x) + rim < motion.wallSize.x / 2 && impact.y > rim,
          "\(id) missing wall contact at the coaching stop")
  }
  if motion.duration >= 3.2 {
    let live = motion.stops.map { motion.cue(at: $0, playing: true) }
    check(live == motion.cues, "\(id) needs at least 0.8 seconds per teaching cue")
  }
  let samples = max(240, Int(ceil(60 * motion.duration)))
  var slopes = [SIMD2<Float>](repeating: .zero, count: ExerciseMotion.orbitAngles.count)
  for mirror in motion.hasMirroredTrack ? [false, true] : [false] {
    let initial = motion.pose(at: 0, mirrored: mirror)
    let start = motion.suspension(for: initial)
    let initialTube = motion.resistanceTube(for: initial)
    var lowest: Float = 1
    var peak: Float = 0
    var extent: Float = 0
    var width: Float = 1
    var when = 0
    var which = 0
    for i in 0...samples {
      let phase = Double(i) / Double(samples)
      let pose = motion.pose(at: phase, mirrored: mirror)
      let rig = AthleteRig.transforms(pose)
      // A hand that starts turning before it leaves the mat can fight the
      // rig's planted palm, even when all wrist landmarks clear the floor.
      for (side, palm) in zip(pose.sides, [13, 22]) {
        if motion.prop == .bell, side.hand == .handle {
          // A hanging bell stays vertical even when the forearm tilts.
          guard let grip = side.gripAxis, abs(grip.y) < 0.001 else {
            reject("\(id) hand tilted off the level handle at frame \(i)")
          }
        }
        guard let axis = side.gripAxis else { continue }
        let normal = rig[palm].columns.1
        check(abs(simd_dot(SIMD4(SIMD3<Float>(axis), 0), normal)) < 0.001,
              "\(id) palm orientation at frame \(i), hand \(palm)")
      }
      let transforms = rig.enumerated().map { k, m in
        var skin = m
        skin.columns.3 = m * SIMD4(-AthleteRig.bind[k], 1)
        return skin
      }
      let positions = vertices.indices.map { n -> SIMD3<Float> in
        var p = SIMD4<Float>.zero
        for j in 0..<4 {
          let k = Int(bones[n][j])
          p += weights[n][j] * (transforms[k] * SIMD4(vertices[n], 1))
        }
        // Off the mat the floor sits a centimetre lower.
        if p.y <= 0.003 && motion.surface == .mat {
          check(abs(p.x) <= Float(mat.width / 2) && abs(p.z - motion.matOffset) <= Float(mat.length / 2),
                "\(id) contact outside mat at frame \(i), vertex \(n), x \(p.x), z \(p.z)")
        }
        if p.y < lowest {
          lowest = p.y
          when = i
          which = n
        }
        return SIMD3(p.x, p.y, p.z)
      }
      // With both heels suspended the load rolls down the back in a crunch.
      // A wide elbow brace transfers it to both forearms instead.
      if motion.prop == .heelStraps {
        let supported = backVertices.contains { abs(positions[$0].y) < 0.002 }
          || forearms.allSatisfy { arm in arm.contains { abs(positions[$0].y) < 0.002 } }
        check(supported, "\(id) unsupported torso in heel cradles at frame \(i)")
      }
      // The head and heels alone cannot support a loaded bridge or a flat bench press.
      let bridge = pose.headOnMat && pose.pelvis.y > pose.head.y && pose.sides.contains { $0.hand.holdsHandle }
      if bridge || (motion.surface == .bench && pose.head.y < pose.chest.y) {
        let pad = motion.bench?.back
        for blade in shoulderBlades {
          let supported = blade.contains { n in
            let p = positions[n]
            if let pad { return abs(pad.rimClearance(p - pad.center)) < 0.002 }
            return abs(p.y) < 0.002
          }
          check(supported, "\(id) unsupported shoulder blade at frame \(i)")
        }
      }
      // Check the collar and shoulders against a 20 mm radius inside the chin.
      let chin = rig[4] * SIMD4<Float>(0, -0.090, 0.046, 1)
      let center = SIMD3(chin.x, chin.y, chin.z)
      check(neckline.allSatisfy { simd_distance_squared(positions[$0], center) >= 0.020 * 0.020 },
            "\(id) chin crosses neckline at frame \(i)")
      if motion.prop.usesBall { validateBall(motion, pose, rig, positions, i) }
      validateBells(motion, pose, positions, i)
      validatePlates(motion, pose, positions, i)
      let trainer = motion.suspension(for: pose, rig: rig)
      if motion.prop == .straps || motion.prop.strapLoop != nil {
        guard let start, let trainer else { reject("\(id) missing suspension anchor at frame \(i)") }
        validateStraps(id, pose, start, trainer, positions, i)
      }
      for pad in motion.bench?.pads ?? [] { validatePad(pad, positions, motion, i) }
      if let bar = motion.bench?.bar { validateBoard(bar, positions, pose, id, i) }
      if motion.surface == .pullUpBar { validatePullUpBar(pose, initial, positions, id, i) }
      if motion.surface == .crossBench {
        let pad = ExerciseMotion.Bench.flat
        let gap = positions.lazy.map(pad.crossClearance).min() ?? .infinity
        check(gap >= -0.001, "\(id) intersects transverse bench at frame \(i)")
        check(gap < 0.002, "\(id) lost bench support at frame \(i)")
      } else if let size = motion.surface.platformSize {
        let inside = positions.contains { p in
          p.y < size.y - 0.001 && abs(p.x) < size.x / 2 - 0.001 && abs(p.z) < size.z / 2 - 0.001
        }
        check(!inside, "\(id) intersects platform at frame \(i)")
        if let back = motion.surface.chairBack {
          let intersects = positions.contains { (simd_abs($0 - back.center) - back.size / 2).max() < -0.001 }
          check(!intersects, "\(id) intersects chair back at frame \(i)")
        }
      }
      if motion.surface == .rower { validateRower(pose, positions, i) }
      if motion.surface.usesPedals { validateBike(pose, positions, id, i, phase) }
      for (a, b, scale) in diameters { width = min(width, simd_distance(positions[a], positions[b]) * scale) }
      // The inner skin on either side of a deep bend must stay on its
      // own side of the crease, even if the middle ring is still round.
      for (joint, axis, region) in creases {
        let center = rig[joint].columns.3
        for n in region {
          let side = vertices[n][axis] - AthleteRig.bind[joint][axis]
          let distance = simd_dot(SIMD4(positions[n], 1) - center, rig[joint][axis])
          check(side * distance > 0, "\(id) crosses joint \(joint) at frame \(i), vertex \(n)")
        }
      }
      for (a, b, scale) in edges { peak = max(peak, simd_distance(positions[a], positions[b]) * scale) }
      let ropes = motion.battleRopes(at: phase, mirrored: mirror)
      if motion.prop == .battleRopes || motion.prop == .invertedRopes {
        validateRopes(ropes, positions, id, i)
      }
      let tube = motion.resistanceTube(for: pose)
      if let tube, let initialTube {
        validateTube(tube, initial: initialTube, pose: pose, skin: positions, id: id, frame: i)
      }
      let band = motion.handBand(for: pose)
      if motion.prop == .handBand {
        guard let band else { reject("\(id) missing band grip at frame \(i)") }
        validateHandBand(band, pose, positions, id, i)
      }
      var props = equipment(motion, pose, ropes, trainer, tube, band)
      if motion.prop == .jumpRope { props += validateJumpRope(motion, pose, positions, id, i) }
      if let band = motion.prop.legBand { props += validateBand(band, rig, positions, id, i) }
      for (index, angle) in ExerciseMotion.orbitAngles.enumerated() {
        let (target, eye) = motion.camera(for: pose, orbit: angle)
        let f = simd_normalize(target - eye)
        let r = simd_normalize(simd_cross(f, SIMD3<Float>(0, 1, 0)))
        let u = simd_cross(r, f)
        func project(_ p: SIMD3<Float>) -> SIMD2<Float> {
          let d = p - eye
          let depth = simd_dot(d, f)
          check(depth > 0.03, "\(id) near plane at frame \(i)")
          return simd_abs(SIMD2(simd_dot(d, r), simd_dot(d, u))) / depth
        }
        var limits = SIMD2<Float>.zero
        for p in positions { limits = simd_max(limits, project(p)) }
        // Keep the unadorned athlete inside the legacy reader's fixed 37° lens too.
        extent = max(extent, max(limits.y, limits.x * 300 / 331) / tan(Float.pi * 37 / 360))
        for p in props { limits = simd_max(limits, project(p)) }
        slopes[index] = simd_max(slopes[index], limits)
      }
    }
    print(
      id, "minimum height", lowest, "at frame", when, "bones", bones[which], "stretch", peak,
      "frame extent", extent, "minimum joint width", width)
    check(lowest >= -0.002, "\(id) below floor at frame \(when), y = \(lowest) m, joints \(bones[which])")
    check(peak < 10, "\(id) mesh stretch \(peak)")
    check(extent < 1, "\(id) frame extent \(extent)")
    check(width > 0.80, "\(id) joint width \(width)")
  }
  // Leave space for the silhouette between the sampled orbit angles.
  return slopes.map { $0 / 0.93 }
}

// Independent clips can share the immutable bind mesh. Collect every
// result before writing any framing data to the candidate pack.
var framing = [String: [SIMD2<Float>]]()
await withTaskGroup(of: (String, [SIMD2<Float>]).self) { group in
  for (id, motion) in motions {
    group.addTask { (id, measure(id, motion)) }
  }
  for await (id, slopes) in group { framing[id] = slopes }
}
try JSONEncoder().encode(framing).write(to: dir.appending(path: "framing.json"))
