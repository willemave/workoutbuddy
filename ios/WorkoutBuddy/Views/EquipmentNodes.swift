import SceneKit
#if canImport(UIKit)
import UIKit
import WorkoutCore
#endif

private typealias Point = SIMD3<Float>

func equipmentSource<T: SIMD>(_ data: [T], _ semantic: SCNGeometrySource.Semantic) -> SCNGeometrySource {
    SCNGeometrySource(data: data.withUnsafeBytes { Data($0) }, semantic: semantic,
                      vectorCount: data.count, usesFloatComponents: T.Scalar.self == Float.self,
                      componentsPerVector: T.scalarCount, bytesPerComponent: MemoryLayout<T.Scalar>.size,
                      dataOffset: 0, dataStride: MemoryLayout<T>.stride)
}

@MainActor extension SCNNode {
    static let railFeet: [Float] = [-0.26, 0.26]

    func part(_ geometry: SCNGeometry, at center: SIMD3<Float>, color: StageColor) -> SCNNode {
        let node = SCNNode(geometry: geometry)
        geometry.firstMaterial?.lightingModel = .physicallyBased
        geometry.firstMaterial?.diffuse.contents = color
        geometry.firstMaterial?.roughness.contents = 0.58
        node.simdPosition = center
        addChildNode(node)
        return node
    }

    @discardableResult
    func block(_ size: SIMD3<Float>, at center: SIMD3<Float>, _ color: StageColor, corner: CGFloat = 0.005) -> SCNNode {
        let shape = SCNBox(width: CGFloat(size.x), height: CGFloat(size.y),
                           length: CGFloat(size.z), chamferRadius: corner)
        shape.chamferSegmentCount = 3
        return part(shape, at: center, color: color)
    }

    func bar(from a: SIMD3<Float>, to b: SIMD3<Float>, radius: CGFloat, color: StageColor) {
        let rod = SCNCylinder(radius: radius, height: CGFloat(simd_distance(a, b)))
        rod.radialSegmentCount = 16
        let node = part(rod, at: (a + b) / 2, color: color)
        node.simdOrientation = simd_quatf(from: [0,1,0], to: simd_normalize(b - a))
    }

    static func medicineBall(slam: Bool) -> SCNNode {
        let node = SCNNode()
        let radius = CGFloat(ExerciseMotion.medicineBallRadius)
        let shell = SCNSphere(radius: radius)
        shell.segmentCount = 80
        let cover = slam ? StageColor(red: 0.23, green: 0.26, blue: 0.32, alpha: 1)
            : StageColor(red: 0.10, green: 0.36, blue: 0.40, alpha: 1)
        let trim = slam ? StageColor(white: 0.12, alpha: 1)
            : StageColor(red: 0.78, green: 0.88, blue: 0.84, alpha: 1)
        _ = node.part(shell, at: .zero, color: cover)
        // Inset the seams to keep them flush under the fingertips.
        let inner = radius - 0.0038
        let offset: CGFloat = 0.045
        for sign: Float in [-1, 1] {
            let seam = SCNTorus(ringRadius: sqrt(inner * inner - offset * offset), pipeRadius: 0.004)
            seam.ringSegmentCount = 96
            seam.pipeSegmentCount = 12
            _ = node.part(seam, at: [0, sign * Float(offset), 0], color: trim)
        }
        return node
    }

    private static func olympicBar() -> SCNNode {
        typealias Bar = ExerciseMotion.BarShape
        let shape = Bar.olympic
        let weight = SCNNode()
        let steel = StageColor(white: 0.72, alpha: 1)
        let edge = StageColor(white: 0.22, alpha: 1)
        let bumper = StageColor(red: 0.065, green: 0.40, blue: 0.29, alpha: 1)
        let label = StageColor(red: 0.44, green: 0.76, blue: 0.62, alpha: 1)
        weight.bar(from: [0, -Bar.collar, 0], to: [0, Bar.collar, 0], radius: CGFloat(Bar.shaftRadius), color: steel)
        for sign: Float in [-1, 1] {
            func disc(_ radius: Float, _ start: Float, _ end: Float, _ color: StageColor) {
                let part = SCNCylinder(radius: CGFloat(radius), height: CGFloat(end - start))
                part.radialSegmentCount = shape.facets
                let center = Point(0, sign * (start + end) / 2, 0)
                let node = weight.part(part, at: center, color: color)
                node.simdOrientation = simd_quatf(angle: .pi / Float(shape.facets), axis: [0,1,0])
            }
            let outer = shape.halfGrip + shape.depth
            disc(0.0141, 0.45, 0.455, edge)
            disc(Bar.sleeveRadius, Bar.collar, Bar.sleeveEnd, steel)
            disc(0.041, Bar.collar, shape.halfGrip, edge)
            disc(shape.radius, shape.halfGrip, outer, bumper)
            disc(0.10, outer, outer + 0.002, edge)
            disc(0.074, outer + 0.002, outer + 0.004, steel)
            disc(0.043, outer + 0.004, outer + 0.045, edge)
            disc(0.021, Bar.sleeveEnd - 0.001, Bar.sleeveEnd + 0.0005, edge)
            for face in [shape.halfGrip, outer] {
                let ring = SCNTorus(ringRadius: 0.193, pipeRadius: 0.003)
                ring.ringSegmentCount = shape.facets
                _ = weight.part(ring, at: [0, sign * face, 0], color: label)
            }
        }
        return weight
    }

    static func loadedBar(_ shape: ExerciseMotion.BarShape) -> SCNNode {
        if shape == .olympic { return olympicBar() }
        let weight = SCNNode()
        let end = Point(0, shape.plateCenter, 0)
        weight.bar(from: -end, to: end, radius: 0.017, color: .lightGray)
        let iron = StageColor(red: 0.27, green: 0.31, blue: 0.37, alpha: 1)
        for sign: Float in [-1, 1] {
            let plate = SCNCylinder(radius: CGFloat(shape.radius), height: CGFloat(shape.depth))
            plate.radialSegmentCount = shape.facets
            let node = weight.part(plate, at: sign * end, color: iron)
            node.simdOrientation = simd_quatf(angle: .pi / Float(shape.facets), axis: [0,1,0])
            let outer = shape.halfGrip + shape.depth
            _ = weight.part(SCNCylinder(radius: 0.029, height: 0.006),
                            at: [0, sign * outer, 0], color: .gray)
            _ = weight.part(SCNCylinder(radius: 0.022, height: 0.004),
                            at: [0, sign * (outer + 0.003), 0], color: iron)
            _ = weight.part(SCNCylinder(radius: 0.025, height: 0.006),
                            at: [0, sign * shape.halfGrip, 0], color: .lightGray)
        }
        return weight
    }

    static func kettlebell(_ shape: ExerciseMotion.Kettlebell) -> SCNNode {
        let bell = SCNNode()
        let iron = StageColor(red: 0.27, green: 0.31, blue: 0.37, alpha: 1)
        bell.part(SCNSphere(radius: 1), at: shape.center, color: iron).simdScale = shape.radii
        let path = shape.handle
        let radius = CGFloat(ExerciseMotion.Kettlebell.handleRadius)
        for (a, b) in zip(path, path.dropFirst()) {
            let tube = SCNCapsule(capRadius: radius, height: CGFloat(simd_distance(a, b)) + 2 * radius)
            tube.radialSegmentCount = 16
            tube.capSegmentCount = 4
            let node = bell.part(tube, at: (a + b) / 2, color: .lightGray)
            node.simdOrientation = simd_quatf(from: [0,1,0], to: simd_normalize(b - a))
        }
        return bell
    }

    static func balanceRail() -> SCNNode {
        let rail = SCNNode()
        _ = rail.part(SCNBox(width: 0.078, height: 0.052, length: 0.66, chamferRadius: 0.021),
                      at: [0,0.993,0], color: .lightGray)
        for z in railFeet {
            rail.bar(from: [0,0.026,z], to: [0,0.984,z], radius: 0.021, color: .gray)
            _ = rail.part(SCNBox(width: 0.331, height: 0.04, length: 0.07, chamferRadius: 0.012),
                          at: [0,0.02,z], color: .darkGray)
        }
        return rail
    }

    static func chair(_ size: SIMD3<Float>, back: (center: SIMD3<Float>, size: SIMD3<Float>)) -> SCNNode {
        let chair = SCNNode()
        let cushion = StageColor(red: 0.19, green: 0.22, blue: 0.27, alpha: 1)
        let rubber = StageColor(white: 0.13, alpha: 1)
        chair.block([size.x, 0.047, size.z], at: [0, size.y - 0.0235, 0], cushion, corner: 0.02)
        chair.block(back.size, at: back.center, cushion, corner: 0.021)
        for side: Float in [-1, 1] {
            let x = side * (size.x / 2 - 0.048)
            for end: Float in [-1, 1] {
                let z = end * (size.z / 2 - 0.043)
                let top = Point(x, size.y - 0.025, z)
                let foot = Point(x, 0.015, z)
                chair.bar(from: foot, to: top, radius: 0.015, color: .gray)
                chair.block([0.04, 0.03, 0.04], at: foot, rubber, corner: 0.009)
            }
            chair.bar(from: [x, size.y - 0.043, back.center.z + 0.018],
                      to: [x, back.center.y, back.center.z], radius: 0.014, color: .gray)
        }
        return chair
    }

    static func platform(_ size: SIMD3<Float>) -> SCNNode {
        let stand = SCNNode()
        let slate = StageColor(red: 0.16, green: 0.20, blue: 0.27, alpha: 1)
        let rubber = StageColor(white: 0.11, alpha: 1)
        let edge = StageColor(red: 0.93, green: 0.39, blue: 0.13, alpha: 1)
        let height = size.y
        stand.block([size.x - 0.032, 0.031, size.z - 0.032], at: [0, 0.0155, 0], rubber, corner: 0.012)
        stand.block([size.x, height - 0.064, size.z], at: [0, height / 2 - 0.013, 0], slate, corner: 0.021)
        stand.block([size.x - 0.013, 0.018, size.z - 0.013], at: [0, height - 0.042, 0], edge)
        stand.block([size.x, 0.036, size.z], at: [0, height - 0.018, 0], rubber, corner: 0.012)
        for sign: Float in [-1, 1] {
            let inset = Point(0, height * 0.46, sign * (size.z / 2 - 0.0005))
            stand.block([0.146, 0.034, 0.003], at: inset, rubber, corner: 0.001)
        }
        return stand
    }

    static func bench(_ model: ExerciseMotion.Bench) -> SCNNode {
        let stand = SCNNode()
        let vinyl = StageColor(red: 0.19, green: 0.22, blue: 0.27, alpha: 1)
        for cushion in model.pads {
            let size = cushion.size
            let pad = SCNBox(width: CGFloat(size.x), height: CGFloat(size.y),
                             length: CGFloat(size.z), chamferRadius: CGFloat(ExerciseMotion.BenchPad.cornerRadius))
            stand.part(pad, at: cushion.center, color: vinyl).simdOrientation = cushion.rotation
        }
        let feet = model.feet
        if let bar = model.bar {
            let grip = SIMD3<Float>(bar.halfSpan, 0, 0)
            stand.bar(from: bar.base, to: bar.center, radius: CGFloat(bar.gripRadius), color: .gray)
            stand.bar(from: bar.center - grip, to: bar.center + grip,
                      radius: CGFloat(bar.gripRadius), color: StrapColor.rubber)
            let roller = SIMD3<Float>(bar.rollerHalfSpan, 0, 0)
            stand.bar(from: bar.center - roller, to: bar.center + roller,
                      radius: CGFloat(bar.rollerRadius), color: vinyl)
        }
        let rail = Point(0, 0.045, 0)
        stand.bar(from: feet[0] + rail, to: feet[1] + rail, radius: 0.027, color: .gray)
        if let seat = model.seat {
            let hinge = model.back.center + model.back.rotation.act([0, -0.045, model.back.size.z / 2 - 0.03])
            stand.bar(from: hinge, to: seat.center - [0, 0.045, 0], radius: 0.025, color: .gray)
        }
        for (foot, pad) in zip(feet, [model.back, model.seat ?? model.back]) {
            let base = SCNBox(width: 0.42, height: 0.062, length: 0.075, chamferRadius: 0.012)
            _ = stand.part(base, at: foot + [0, 0.031, 0], color: .darkGray)
            let mount = pad.center + pad.rotation.act([0, -0.034, 0.83 * (foot.z - pad.center.z)])
            stand.bar(from: foot + rail, to: mount, radius: 0.032, color: .gray)
        }
        return stand
    }

    // The camera tracks the walker. Match the ground marks to the distance
    // a planted foot travels backwards in one step, including when scrubbing.
    static var laneRows: ClosedRange<Int> { -4...7 }

    static func laneMarks() -> [SCNNode] {
        laneRows.map { i in
            let row = SCNNode()
            let dash = SCNPlane(width: i.isMultiple(of: 3) ? 0.104 : 0.058, height: 0.022)
            for x: Float in [-0.32, 0.32] {
                let tick = row.part(dash, at: [x, 0, 0], color: .lightGray)
                tick.castsShadow = false
                tick.eulerAngles.x = -.pi / 2
                tick.geometry?.firstMaterial?.writesToDepthBuffer = false
            }
            return row
        }
    }
}

@MainActor struct PullUpNodes {
    let root = SCNNode()
    private var uprights = [SCNNode]()

    init() {
        typealias Bar = ExerciseMotion.PullUpBar
        let steel = StageColor(white: 0.63, alpha: 1)
        let paint = StageColor(white: 0.31, alpha: 1)
        let rubber = StageColor(white: 0.16, alpha: 1)
        let span = Point(Bar.halfSpan, 0, 0)
        root.bar(from: Bar.center - span, to: Bar.center + span, radius: CGFloat(Bar.radius), color: steel)
        let w = Bar.postSize, y = Bar.center.y
        for x in Bar.sides {
            root.block([w, 0.05, Bar.baseDepth], at: [x, 0.028, 0], paint)
            for sign: Float in [-1, 1] {
                let end = sign * (Bar.baseDepth / 2 - 0.034)
                root.block([w + 0.01, 0.06, 0.07], at: [x, 0.03, end], rubber)
            }
            let frame = SCNNode()
            root.addChildNode(frame)
            uprights.append(frame)
            frame.block([w, y - 0.08, w], at: [x, 0.05 + (y - 0.08) / 2, Bar.postZ], paint)
            frame.block([w, w, w - Bar.postZ], at: [x, y, Bar.postZ / 2], paint)
            frame.bar(from: [x, y - 0.27, Bar.postZ], to: [x, y, -0.09], radius: 0.019, color: paint)
            let edge = x.sign == .minus ? -Bar.halfSpan : Bar.halfSpan
            root.bar(from: [edge, y, 0], to: [0.95 * edge, y, 0], radius: 0.023, color: rubber)
        }
    }

    func update(eye: SIMD3<Float>, target: SIMD3<Float>) {
        // As the camera crosses the side, keep the grip visible through the nearer upright.
        let direction = simd_normalize(SIMD2(eye.x - target.x, eye.z - target.z))
        for (x, frame) in zip(ExerciseMotion.PullUpBar.sides, uprights) {
            let near = (x - target.x) * direction.y + target.z * direction.x
            let far = near - ExerciseMotion.PullUpBar.postZ * direction.x
            let gap = near * far < 0 ? 0 : min(abs(near), abs(far))
            let fade = simd_smoothstep(0.12, 0.42, gap)
            frame.opacity = x * direction.x > 0 ? CGFloat(0.1 + 0.9 * fade) : 1
        }
    }
}

@MainActor struct WallNodes {
    let root = SCNNode()
    let motionID: String
    private let back = [SCNNode(), SCNNode()]
    private let arms = [SCNNode(), SCNNode()]

    init(_ motion: ExerciseMotion, shadow: SCNPlane) {
        motionID = motion.id
        let size = motion.wallSize
        let z = ExerciseMotion.wallZ
        let panel = SCNBox(width: CGFloat(size.x), height: CGFloat(size.y), length: 0.032, chamferRadius: 0.006)
        let slate = StageColor(red: 0.18, green: 0.22, blue: 0.28, alpha: 1)
        root.part(panel, at: [0, size.y / 2, z + 0.016], color: slate).castsShadow = false
        if let target = motion.wallTarget {
            let radius = CGFloat(ExerciseMotion.targetRadius)
            let ring = SCNTube(innerRadius: radius - 0.032, outerRadius: radius, height: 0.001)
            ring.radialSegmentCount = 80
            let paint = StageColor(red: 0.95, green: 0.54, blue: 0.19, alpha: 1)
            let marker = root.part(ring, at: [target.x, target.y, z - 0.0002], color: paint)
            marker.eulerAngles.x = .pi / 2
            marker.castsShadow = false
        }
        let base = SCNBox(width: CGFloat(size.x), height: 0.072, length: 0.05, chamferRadius: 0.004)
        _ = root.part(base, at: [0, 0.036, z + 0.007], color: .darkGray)
        for contact in back + arms {
            contact.geometry = shadow
            contact.castsShadow = false
            contact.eulerAngles.y = .pi
            root.addChildNode(contact)
        }
    }

    func update(_ pose: AthletePose) {
        let z = ExerciseMotion.wallZ - 0.0001
        for (contact, point) in zip(back, [pose.pelvis, pose.chest]) {
            contact.isHidden = z - Float(point.z) > 0.15
            contact.simdScale = [0.53, 0.56, 1]
            contact.simdPosition = [Float(point.x), Float(point.y) + 0.017, z]
        }
        for (contact, arm) in zip(arms, pose.sides) {
            contact.isHidden = z - Float(arm.wrist.z) > 0.06
            let sliding = z - Float(arm.elbow.z) < 0.06
            let point = sliding ? 0.5 * (arm.wrist + arm.elbow) : arm.fingers
            contact.simdScale = sliding ? [0.18, 0.54, 1] : [0.20, 0.39, 1]
            contact.simdPosition = [Float(point.x), Float(point.y) + 0.017, z]
        }
    }
}

@MainActor private enum StrapColor {
    static let orange = StageColor(red: 0.99, green: 0.37, blue: 0.09, alpha: 1)
    static let fabric = StageColor(red: 0.32, green: 0.37, blue: 0.44, alpha: 1)
    static let rubber = StageColor(red: 0.14, green: 0.17, blue: 0.22, alpha: 1)
}

@MainActor private extension SCNNode {
    static func forkHandle(hasLoop: Bool = false) -> SCNNode {
        let grip = SCNNode()
        typealias Handle = ExerciseMotion.Suspension.Handle
        let radius = CGFloat(ExerciseMotion.Suspension.handleRadius)
        grip.bar(from: [-0.071, 0, 0], to: [0.071, 0, 0], radius: radius, color: StrapColor.rubber)
        for side: Float in [-1, 1] {
            let end = Point(side * Handle.halfWidth, 0, 0)
            grip.bar(from: 0.89 * end, to: end, radius: 0.019, color: StrapColor.orange)
            // The stiff cuffs let the webbing clear the thumb before it converges.
            let radius = CGFloat(Handle.cordRadius)
            let joint = hasLoop ? end : end + Point(0, Handle.cuffLength, 0)
            if !hasLoop {
                grip.bar(from: end, to: joint, radius: radius, color: StrapColor.rubber)
                _ = grip.part(SCNSphere(radius: radius), at: joint, color: StrapColor.rubber)
            }
            grip.bar(from: joint, to: [0, Handle.forkHeight, 0], radius: radius, color: StrapColor.fabric)
        }
        return grip
    }

    func place(_ grip: ExerciseMotion.Suspension.Handle) {
        let y = simd_normalize(grip.fork - grip.center)
        let z = simd_normalize(simd_cross(grip.axis, y))
        simdOrientation = simd_quatf(simd_float3x3(grip.axis, y, z))
        simdPosition = grip.center
    }

    func span(from start: Point, to end: Point) {
        let delta = end - start
        simdPosition = start
        simdScale = [1, simd_length(delta), 1]
        simdOrientation = simd_quatf(from: [0, 1, 0], to: simd_normalize(delta))
    }
}

@MainActor struct SuspensionNodes {
    let root = SCNNode()
    private let mount = SCNNode()
    private let junction = SCNNode()
    private let webbing = SCNNode()
    private let lines: [SCNNode]
    private let handles: [SCNNode]
    let loop: ExerciseMotion.StrapLoop?
    private let cradles: [SCNNode]

    init(loop: ExerciseMotion.StrapLoop?) {
        self.loop = loop
        let ends = 0..<(loop == .rearInstep ? 1 : 2)
        lines = ends.map { _ in SCNNode() }
        handles = ends.map { _ in SCNNode.forkHandle(hasLoop: loop != nil) }
        cradles = loop.map { shape in ends.map { _ in Self.cradle(shape) } } ?? []
        mount.block([0.17, 0.012, 0.09], at: [0, 0.046, 0], .gray)
        for sign: Float in [-1, 1] {
            let x = 0.026 * sign
            mount.bar(from: [x, 0, 0], to: [x, 0.04, 0], radius: 0.009, color: .lightGray)
            mount.bar(from: [sign * 0.06, 0.033, 0], to: [sign * 0.06, 0.04, 0], radius: 0.011, color: StrapColor.rubber)
        }
        mount.bar(from: [-0.035, 0, 0], to: [0.035, 0, 0], radius: 0.009, color: .lightGray)
        junction.bar(from: [-0.024, 0, 0], to: [0.024, 0, 0], radius: 0.022, color: .lightGray)
        webbing.block([0.035, 1, 0.012], at: [0, 0.5, 0], StrapColor.fabric, corner: 0.002)
        for node in [mount, junction, webbing] + lines + handles + cradles { root.addChildNode(node) }
        for line in lines {
            line.block([0.03, 0.76, 0.011], at: [0, 0.62, 0], StrapColor.fabric, corner: 0.002)
            line.block([0.03, 0.22, 0.011], at: [0, 0.11, 0], StrapColor.orange, corner: 0.002)
            line.block([0.042, 0.035, 0.018], at: [0, 0.228, 0], .lightGray)
        }
    }

    private static func cradle(_ loop: ExerciseMotion.StrapLoop) -> SCNNode {
        let path = loop.path
        var vertices = [Point](), normals = [Point](), indices = [UInt16]()
        for (i, center) in path.enumerated() {
            let tangent = path[min(i + 1, path.count - 1)] - path[max(0, i - 1)]
            let edge = loop.across * (i == 0 || i == path.count - 1 ? 0.01 : 0.016)
            let normal = simd_normalize(simd_cross(tangent, edge))
            vertices += [center - edge, center + edge]
            normals += [normal, normal]
            if i > 0 {
                let j = UInt16(i * 2)
                indices += [j - 2, j, j - 1, j - 1, j, j + 1]
            }
        }
        let faces = SCNGeometryElement(indices: indices, primitiveType: .triangles)
        let geometry = SCNGeometry(sources: [equipmentSource(vertices, .vertex), equipmentSource(normals, .normal)],
                                   elements: [faces])
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.isDoubleSided = true
        material.roughness.contents = 0.8
        material.diffuse.contents = StageColor(red: 0.88, green: 0.34, blue: 0.08, alpha: 1)
        geometry.materials = [material]
        return SCNNode(geometry: geometry)
    }

    func update(_ trainer: ExerciseMotion.Suspension) {
        mount.simdPosition = trainer.anchor
        junction.simdPosition = trainer.junction
        webbing.span(from: trainer.junction, to: trainer.anchor)
        for (i, grip) in trainer.handles.enumerated() {
            lines[i].span(from: grip.fork, to: trainer.junction)
            handles[i].place(grip)
            if let placement = grip.loopTransform {
                cradles[i].simdTransform = placement
            }
        }
    }
}

@MainActor struct HandBandNodes {
    private typealias Band = ExerciseMotion.HandBand
    let root = SCNNode()
    private let grips = [SCNNode(), SCNNode()]
    private let ribbon: SCNNode

    init() {
        let red = StageColor(red: 0.97, green: 0.14, blue: 0.25, alpha: 1)
        ribbon = root.block([1, Band.width, Band.thickness], at: .zero, red, corner: 0.002)
        for grip in grips {
            root.addChildNode(grip)
            grip.bar(from: .zero, to: [0, 1, 0], radius: CGFloat(Band.radius), color: red)
        }
    }

    func update(_ band: ExerciseMotion.HandBand) {
        for (node, grip) in zip(grips, band.grips) {
            node.span(from: grip.tail, to: grip.exit)
        }
        ribbon.simdPosition = band.center
        ribbon.simdScale = [band.span, 1, 1]
        ribbon.simdOrientation = simd_quatf(band.basis)
    }
}

@MainActor struct ResistanceTubeNodes {
    private typealias Tube = ExerciseMotion.ResistanceTube
    let root = SCNNode()
    private let handles = [SCNNode.forkHandle(), SCNNode.forkHandle()]
    private let floor = SCNNode()
    private let lines = [SCNNode(), SCNNode()]
    private let bends = [SCNNode(), SCNNode()]

    init() {
        let red = StageColor(red: 0.94, green: 0.19, blue: 0.27, alpha: 1)
        let radius = CGFloat(Tube.radius)
        for node in handles + lines + bends + [floor] { root.addChildNode(node) }
        for line in lines + [floor] {
            line.bar(from: .zero, to: [0, 1, 0], radius: radius, color: red)
        }
        for bend in bends {
            _ = bend.part(SCNSphere(radius: radius), at: .zero, color: red)
            bend.bar(from: .zero, to: [0, Tube.bendLength, 0], radius: radius, color: red)
        }
        for handle in handles {
            let fork = ExerciseMotion.Suspension.Handle.forkHeight
            handle.bar(from: [0, fork, 0], to: [0, fork + Tube.connectorLength, 0],
                       radius: CGFloat(Tube.connectorRadius), color: StrapColor.rubber)
        }
    }

    func update(_ tube: ExerciseMotion.ResistanceTube) {
        for (i, end) in tube.ends.enumerated() {
            handles[i].place(end.handle)
            lines[i].span(from: end.exit, to: end.handle.fork)
            bends[i].simdPosition = end.exit
            bends[i].simdOrientation = simd_quatf(from: [0, 1, 0], to: end.inward)
        }
        floor.isHidden = tube.floorSpan == nil
        if let span = tube.floorSpan { floor.span(from: span.start, to: span.end) }
    }
}

/// Each outer arc follows one leg. The two connecting panels are part
/// of the same skin so there's no seam as the legs turn or separate.
@MainActor struct LegBandNodes {
    let root = SCNNode()
    let rings = (0..<LegBand.frameCount).map { _ in SCNNode() }

    init() {
        rings.forEach(root.addChildNode)
        let width = LegBand.columns
        var vertices = [Point](), colors = [Point](), indices = [UInt16]()
        var joints = [SIMD4<UInt16>](), weights = [SIMD4<Float>]()
        let seams: [Float] = [0, 0.15, 0.23, 1, 1.77, 1.85, 2]
        for (row, fraction) in seams.enumerated() {
            let lower = min(Int(fraction), 1)
            let mix = fraction - Float(lower)
            let color: Point = row < 2 || row > 4 ? [0.047, 0.26, 0.31] : [0.043, 0.76, 0.72]
            for (i, normal) in LegBand.normals.enumerated() {
                vertices.append(normal)
                colors.append(color)
                let bone = UInt16(lower * 2 + i / (LegBand.steps + 1))
                joints.append([bone, bone + 2, 0, 0])
                weights.append([1 - mix, mix, 0, 0])
                if row == 0 { continue }
                let a = UInt16((row - 1) * width + i)
                let b = UInt16((row - 1) * width + (i + 1) % width)
                let next = UInt16(width)
                indices += [a, b, a + next, b, b + next, a + next]
            }
        }
        let faces = SCNGeometryElement(indices: indices, primitiveType: .triangles)
        let geometry = SCNGeometry(sources: [equipmentSource(vertices, .vertex), equipmentSource(vertices, .normal),
                                             equipmentSource(colors, .color)], elements: [faces])
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.roughness.contents = 0.77
        material.isDoubleSided = true
        geometry.materials = [material]
        let node = SCNNode(geometry: geometry)
        node.skinner = SCNSkinner(baseGeometry: geometry, bones: rings,
                                  boneInverseBindTransforms: rings.map { _ in NSValue(scnMatrix4: SCNMatrix4Identity) },
                                  boneWeights: equipmentSource(weights, .boneWeights),
                                  boneIndices: equipmentSource(joints, .boneIndices))
        node.boundingBox = (SCNVector3(-1.4, -0.1, -1.4), SCNVector3(1.4, 2.4, 1.4))
        root.addChildNode(node)
    }

    func update(_ placement: LegBand, _ rig: [simd_float4x4]) {
        for (node, frame) in zip(rings, placement.transforms(rig)) { node.simdTransform = frame }
    }
}
