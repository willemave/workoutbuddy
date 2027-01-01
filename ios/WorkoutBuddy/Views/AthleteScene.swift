import SceneKit
#if canImport(UIKit)
import SwiftUI
import WorkoutCore
typealias StageColor = UIColor
#else
import AppKit
typealias StageColor = NSColor
#endif

private typealias Point = SIMD3<Float>

private extension AthleteMesh {
    @MainActor func skin(_ nodes: [SCNNode]) -> SCNSkinner {
        func source<T: SIMD>(_ data: Data, _ semantic: SCNGeometrySource.Semantic, _ type: T.Type) -> SCNGeometrySource {
            let stride = T.scalarCount * MemoryLayout<T.Scalar>.size
            return SCNGeometrySource(data: data, semantic: semantic, vectorCount: data.count / stride,
                                     usesFloatComponents: T.Scalar.self == Float.self,
                                     componentsPerVector: T.scalarCount, bytesPerComponent: MemoryLayout<T.Scalar>.size,
                                     dataOffset: 0, dataStride: stride)
        }
        let faces = SCNGeometryElement(data: indices, primitiveType: .triangles,
                                       primitiveCount: indices.count / (3 * MemoryLayout<UInt16>.size),
                                       bytesPerIndex: MemoryLayout<UInt16>.size)
        let geometry = SCNGeometry(sources: [source(vertices, .vertex, Point.self),
                                            source(normals, .normal, Point.self),
                                            source(colors, .color, Point.self)], elements: [faces])
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.roughness.contents = 0.79
        geometry.materials = [material]
        let bind = AthleteRig.bind.map { point in
            NSValue(scnMatrix4: SCNMatrix4MakeTranslation(-SCNFloat(point.x), -SCNFloat(point.y), -SCNFloat(point.z)))
        }
        return SCNSkinner(baseGeometry: geometry, bones: nodes, boneInverseBindTransforms: bind,
                          boneWeights: source(weights, .boneWeights, SIMD4<Float>.self),
                          boneIndices: source(bones, .boneIndices, SIMD4<UInt16>.self))
    }
}

#if canImport(UIKit)
extension AthleteScene: UIViewRepresentable {}
#endif

@MainActor struct AthleteScene {
    let motion: ExerciseMotion
    let progress: Double
    let mirrored: Bool
    let orbit: Double
    let aspect: Double
    var avatar: AthleteAvatar = .male

    #if canImport(UIKit)
    @Environment(AppModel.self) private var model
    func makeCoordinator() -> Studio { Studio(override: model.content?.athlete(for: motion, avatar: avatar), avatar: avatar) }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = StageColor(white: 0.048, alpha: 1)
        view.antialiasingMode = .multisampling4X
        view.isUserInteractionEnabled = false
        view.rendersContinuously = false
        view.isPlaying = false
        view.preferredFramesPerSecond = 60
        context.coordinator.view = view
        view.scene = context.coordinator.scene
        view.pointOfView = context.coordinator.camera
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        context.coordinator.syncAvatar(avatar, override: model.content?.athlete(for: motion, avatar: avatar))
        context.coordinator.update(self)
        view.setNeedsDisplay()
    }
    #endif

    @MainActor final class Studio {
        let scene = SCNScene()
        let camera = SCNNode()
        private let body = SCNNode()
        private let joints = AthleteRig.bind.map { _ in SCNNode() }
        private var barShape: ExerciseMotion.BarShape?
        private var barNodes = [SCNNode]()
        private let mat = SCNNode()
        private let ground = SCNNode(geometry: SCNPlane(width: 32, height: 32))
        private let footprint = SCNPlane(width: 1, height: 1)
        private var shadows = [SCNNode]()
        private var path = [SCNNode]()
        private var lastSide: Bool?
        weak var view: SCNView?
        private let bells = [SCNNode.kettlebell(.standard), SCNNode.kettlebell(.standard)]
        private let wideBell = SCNNode.kettlebell(.wide)
        private let rail = SCNNode.balanceRail()
        private var support: SCNNode?
        private var wall: WallNodes?
        private var rack: PullUpNodes?
        private var rower: RowerNodes?
        private var bike: BikeNodes?
        private var medicineBall: (node: SCNNode, slam: Bool)?
        private var straps: SuspensionNodes?
        private var tube: ResistanceTubeNodes?
        private var handBand: HandBandNodes?
        private var jumpRope: SCNNode?
        private var ropes: RopeNodes?
        private var band: LegBandNodes?
        private var marks = [SCNNode]()
        private var surface = ExerciseMotion.Surface.floor
        private var currentAvatar: AthleteAvatar?
        private var meshTask: Task<Void, Never>?
        private static var meshCache: [AthleteAvatar: Task<AthleteMesh?, Never>] = [:]

        static func preload(_ avatar: AthleteAvatar) {
            _ = mesh(for: avatar)
        }

        private static func mesh(for avatar: AthleteAvatar) -> Task<AthleteMesh?, Never> {
            if let existing = meshCache[avatar] { return existing }
            let task = Task.detached(priority: .userInitiated) { () -> AthleteMesh? in
                do {
                    guard let url = Bundle.main.url(forResource: avatar.resourceName, withExtension: "bin") else {
                        assertionFailure("\(avatar.resourceName) missing")
                        return nil
                    }
                    return try AthleteMesh(data: Data(contentsOf: url))
                } catch {
                    assertionFailure("Invalid skinned athlete \(avatar.resourceName): \(error)")
                    return nil
                }
            }
            meshCache[avatar] = task
            return task
        }

        private func attach(_ mesh: AthleteMesh) {
            let skin = mesh.skin(joints)
            body.geometry = skin.baseGeometry
            body.skinner = skin
            body.boundingBox = (SCNVector3(-1.4,-0.1,-1.4), SCNVector3(1.4,2.4,1.4))
            if let view { view.setNeedsDisplay(view.bounds) }
        }

        func syncAvatar(_ avatar: AthleteAvatar, override: AthleteMesh?) {
            guard currentAvatar != avatar else { return }
            loadMesh(avatar: avatar, override: override)
        }

        private func loadMesh(avatar: AthleteAvatar, override: AthleteMesh?) {
            meshTask?.cancel()
            currentAvatar = avatar
            if let override {
                attach(override)
                return
            }
            let loader = Self.mesh(for: avatar)
            meshTask = Task { [weak self] in
                guard let mesh = await loader.value, !Task.isCancelled, self?.currentAvatar == avatar else { return }
                self?.attach(mesh)
            }
        }

        init(override: AthleteMesh?, avatar: AthleteAvatar = .male) {
            let root = scene.rootNode
            camera.camera = SCNCamera()
            camera.camera?.projectionDirection = .vertical
            camera.camera?.zNear = 0.03
            root.addChildNode(camera)
            root.addChildNode(body)
            joints.forEach(root.addChildNode)
            loadMesh(avatar: avatar, override: override)
            @discardableResult
            func light(_ type: SCNLight.LightType, _ position: Point, _ temperature: CGFloat, _ intensity: CGFloat) -> SCNLight {
                let node = SCNNode()
                let bulb = SCNLight()
                bulb.type = type
                bulb.temperature = temperature
                bulb.intensity = intensity
                node.light = bulb
                node.simdPosition = position
                node.look(at: SCNVector3Zero)
                root.addChildNode(node)
                return bulb
            }
            let key = light(.directional, [-2,6,3], 5400, 980)
            // Anchor the shadow map to the training area as the viewer orbits.
            key.castsShadow = true
            key.automaticallyAdjustsShadowProjection = false
            key.orthographicScale = 2.5
            key.zNear = 3
            key.zFar = 11
            key.forcesBackFaceCasters = true
            key.shadowMapSize = CGSize(width: 768, height: 768)
            key.shadowSampleCount = 8
            key.shadowRadius = 5
            key.shadowColor = StageColor.black.withAlphaComponent(0.78)
            light(.directional, [4,3,2], 6400, 610)
            light(.directional, [-1,2,-4], 8500, 920)
            light(.ambient, [0,1,1], 6500, 290)

            scene.fogColor = StageColor(white: 0.048, alpha: 1)
            scene.fogStartDistance = 5
            scene.fogEndDistance = 11
            ground.geometry?.firstMaterial?.diffuse.contents = StageColor(white: 0.09, alpha: 1)
            ground.castsShadow = false
            ground.eulerAngles.x = -.pi / 2
            root.addChildNode(ground)
            let size = ExerciseMotion.matSize
            mat.geometry = SCNBox(width: size.width, height: 0.01, length: size.length, chamferRadius: 0.005)
            mat.geometry?.firstMaterial?.diffuse.contents = StageColor(red: 0.15, green: 0.19, blue: 0.26, alpha: 1)
            mat.position.y = -0.006
            root.addChildNode(mat)
            func shadow(in context: CGContext) {
                let colors = [StageColor.black.cgColor, StageColor.clear.cgColor] as CFArray
                guard let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: nil) else { return }
                let center = CGPoint(x: 48, y: 48)
                context.drawRadialGradient(gradient, startCenter: center, startRadius: 0,
                                           endCenter: center, endRadius: 48, options: [])
            }
            let shadowSize = CGSize(width: 96, height: 96)
            #if canImport(UIKit)
            let contact = UIGraphicsImageRenderer(size: shadowSize).image { shadow(in: $0.cgContext) }
            #else
            let contact = NSImage(size: shadowSize, flipped: false) { _ in
                guard let context = NSGraphicsContext.current else { return false }
                shadow(in: context.cgContext)
                return true
            }
            #endif
            footprint.firstMaterial?.lightingModel = .constant
            footprint.firstMaterial?.diffuse.contents = contact
            footprint.firstMaterial?.writesToDepthBuffer = false
            bells.forEach(root.addChildNode)
            root.addChildNode(wideBell)
            root.addChildNode(rail)
        }

        private func trace(_ input: AthleteScene) {
            guard lastSide != input.mirrored else { return }
            lastSide = input.mirrored
            path.forEach { $0.removeFromParentNode() }
            path.removeAll()
            let points = (0...32).compactMap { index in
                input.motion.pose(at: 0.24 + 0.44 * Double(index) / 32, mirrored: input.mirrored).weight
            }.map { Point($0) - Point(0,0,0.06) }
            for (a,b) in zip(points, points.dropFirst()) {
                let link = SCNCylinder(radius: 0.008, height: CGFloat(simd_distance(a,b)) + 0.003)
                link.firstMaterial?.lightingModel = .constant
                link.firstMaterial?.diffuse.contents = StageColor.systemOrange
                let node = SCNNode(geometry: link)
                node.castsShadow = false
                node.simdPosition = (a + b) / 2
                node.simdOrientation = simd_quatf(from: [0,1,0], to: simd_normalize(b - a))
                scene.rootNode.addChildNode(node)
                path.append(node)
            }
        }

        // The cast shadow shows the direction of the light. Contact darkening
        // fades and spreads as each part lifts off the ground.
        private func updateShadows(_ pose: AthletePose, motion: ExerciseMotion) {
            var count = 0
            func shade(_ point: Point, _ radius: Float, width: Float = 0.24, depth: Float? = nil) {
                var plane: Float = 0
                var room = SIMD2<Float>(repeating: .infinity)
                if let size = motion.surface.platformSize, point.y > size.y {
                    let bounds = SIMD2(size.x - 2 * abs(point.x), size.z - 2 * abs(point.z)) - 0.022
                    if bounds.min() > 0 {
                        plane = size.y
                        room = bounds
                    }
                }
                let gap = max(0, point.y - radius - plane)
                guard gap < 0.32 else { return }
                if count == shadows.count {
                    let node = SCNNode(geometry: footprint)
                    node.castsShadow = false
                    node.eulerAngles.x = -.pi / 2
                    scene.rootNode.addChildNode(node)
                    shadows.append(node)
                }
                let node = shadows[count]
                count += 1
                let strength = 1 - gap / 0.32
                let spread = 1.8 * gap
                node.isHidden = false
                node.opacity = CGFloat(0.9 * strength * strength)
                node.simdScale = [min(width + spread, room.x), min((depth ?? width) + spread, room.y), 1]
                node.simdPosition = [point.x, plane + 0.001, point.z]
            }
            shade(Point(pose.head), 0.107, width: 0.40)
            shade(Point(pose.chest), 0.10, width: 0.67)
            shade(Point(pose.pelvis), 0.095, width: 0.56)
            for side in pose.sides {
                shade(Point(side.ankle), 0.074, width: 0.32)
                shade(Point(side.toe), 0.036, width: 0.30)
                shade(Point(side.knee), 0.057, width: 0.33)
                shade(Point(side.elbow), 0.042)
                shade(Point(side.wrist), 0.038)
                shade(Point(side.fingers), 0.018)
            }
            for weight in barNodes {
                let shape = motion.barShape
                let offset = weight.simdOrientation.act(Point(0, shape.plateCenter, 0))
                shade(weight.simdPosition - offset, shape.halfHeight)
                shade(weight.simdPosition + offset, shape.halfHeight)
            }
            if let medicineBall {
                shade(medicineBall.node.simdPosition, ExerciseMotion.medicineBallRadius, width: 0.39)
            }
            if !wideBell.isHidden {
                let shape = motion.bellShape
                let center = wideBell.simdTransform * SIMD4(shape.center, 1)
                shade(Point(center.x, center.y, center.z), shape.radii.y, width: 0.40)
            }
            if !rail.isHidden {
                for z in SCNNode.railFeet {
                    shade(rail.simdPosition + [0, 0, z], 0, width: 0.67, depth: 0.22)
                }
            }
            for foot in motion.bench?.feet ?? [] {
                shade(foot, 0, width: 0.77, depth: 0.23)
            }
            if surface == .crossBench {
                let flat = ExerciseMotion.Bench.flat
                for foot in flat.feet {
                    shade([foot.z - flat.back.center.z, 0, 0], 0, width: 0.23, depth: 0.77)
                }
            } else if surface == .pullUpBar {
                for x in ExerciseMotion.PullUpBar.sides {
                    shade([x, 0, 0], 0, width: 0.23, depth: 1.6)
                }
            } else if let size = motion.surface.platformSize {
                shade(.zero, 0, width: size.x * 1.85, depth: size.z * 1.95)
            }
            if surface == .wall { shade([0, 0, ExerciseMotion.wallZ], 0, width: 1.78, depth: 0.20) }
            if rower != nil || bike != nil {
                let feet = rower != nil ? ExerciseMotion.Rower.feet : ExerciseMotion.Bike.feet
                for z in feet { shade([0, 0, z], 0, width: 1.03, depth: 0.24) }
            }
            for node in shadows.dropFirst(count) { node.isHidden = true }
        }

        private func track(_ input: AthleteScene) {
            guard let lane = input.motion.lane(at: input.progress) else {
                marks.forEach { $0.removeFromParentNode() }
                marks.removeAll()
                return
            }
            if marks.isEmpty {
                marks = SCNNode.laneMarks()
                marks.forEach(scene.rootNode.addChildNode)
            }
            for (i, node) in zip(SCNNode.laneRows, marks) {
                let offset = Float(i) / 3 - lane.phase
                node.simdPosition.z = offset * lane.step
                node.opacity = CGFloat(0.58 * (1 - simd_smoothstep(0.62, 1.28, abs(offset))))
            }
        }

        func update(_ input: AthleteScene) {
            let pose = input.motion.pose(at: input.progress, mirrored: input.mirrored)
            let load = input.motion.prop
            SCNTransaction.begin()
            SCNTransaction.disableActions = true
            defer { SCNTransaction.commit() }
            let rig = AthleteRig.transforms(pose)
            for (node, transform) in zip(joints, rig) { node.simdTransform = transform }
            if let placement = load.legBand {
                if band == nil {
                    let loop = LegBandNodes()
                    scene.rootNode.addChildNode(loop.root)
                    band = loop
                }
                band?.update(placement, rig)
            } else if let band {
                band.root.removeFromParentNode()
                self.band = nil
            }
            mat.simdPosition.z = input.motion.matOffset
            mat.isHidden = input.motion.surface != .mat
            ground.position.y = mat.isHidden ? -0.001 : -0.011
            let newWall = input.motion.surface == .wall && wall?.motionID != input.motion.id
            if surface != input.motion.surface || newWall {
                surface = input.motion.surface
                support?.removeFromParentNode()
                wall = surface == .wall ? WallNodes(input.motion, shadow: footprint) : nil
                rack = surface == .pullUpBar ? PullUpNodes() : nil
                rower = surface == .rower ? RowerNodes() : nil
                bike = surface.usesPedals ? BikeNodes(fan: surface == .airBike) : nil
                if surface == .crossBench {
                    let flat = ExerciseMotion.Bench.flat
                    let bench = SCNNode.bench(flat)
                    bench.eulerAngles.y = .pi / 2
                    bench.simdPosition.x = -flat.back.center.z
                    support = bench
                } else if let rack {
                    support = rack.root
                } else if let size = input.motion.surface.platformSize {
                    if let back = input.motion.surface.chairBack {
                        support = .chair(size, back: back)
                    } else {
                        support = .platform(size)
                    }
                } else {
                    support = wall?.root ?? rower?.root ?? bike?.root ?? input.motion.bench.map(SCNNode.bench)
                }
                if let support { scene.rootNode.addChildNode(support) }
            }
            wall?.update(pose)
            rower?.update(pose)
            bike?.update(pose)
            if let transform = input.motion.jumpRopeTransform(for: pose) {
                if jumpRope == nil {
                    let node = SCNNode.jumpRope()
                    scene.rootNode.addChildNode(node)
                    jumpRope = node
                }
                jumpRope?.simdTransform = transform
            } else if let jumpRope {
                jumpRope.removeFromParentNode()
                self.jumpRope = nil
            }
            let paths = input.motion.battleRopes(at: input.progress, mirrored: input.mirrored)
            if !paths.isEmpty {
                if ropes == nil {
                    let nodes = RopeNodes()
                    scene.rootNode.addChildNode(nodes.root)
                    ropes = nodes
                }
                ropes?.update(paths)
            } else if let ropes {
                ropes.root.removeFromParentNode()
                self.ropes = nil
            }
            if let suspension = input.motion.suspension(for: pose, rig: rig) {
                if straps == nil || straps?.loop != suspension.loop {
                    straps?.root.removeFromParentNode()
                    let nodes = SuspensionNodes(loop: suspension.loop)
                    scene.rootNode.addChildNode(nodes.root)
                    straps = nodes
                }
                straps?.update(suspension)
            } else if let straps {
                straps.root.removeFromParentNode()
                self.straps = nil
            }
            if let band = input.motion.handBand(for: pose) {
                if handBand == nil {
                    let nodes = HandBandNodes()
                    scene.rootNode.addChildNode(nodes.root)
                    handBand = nodes
                }
                handBand?.update(band)
            } else if let handBand {
                handBand.root.removeFromParentNode()
                self.handBand = nil
            }
            if let elastic = input.motion.resistanceTube(for: pose) {
                if tube == nil {
                    let nodes = ResistanceTubeNodes()
                    scene.rootNode.addChildNode(nodes.root)
                    tube = nodes
                }
                tube?.update(elastic)
            } else if let tube {
                tube.root.removeFromParentNode()
                self.tube = nil
            }
            if load.usesBall, let center = pose.weight {
                let slam = load == .slamBall
                if medicineBall?.slam != slam {
                    medicineBall?.node.removeFromParentNode()
                    let ball = SCNNode.medicineBall(slam: slam)
                    scene.rootNode.addChildNode(ball)
                    medicineBall = (ball, slam)
                }
                medicineBall?.node.simdPosition = SIMD3<Float>(center)
                if load == .rollingBall {
                    // Use distance along the mat so a pause, scrub or change of side keeps the seams in place.
                    let angle = -Float(center.x) / ExerciseMotion.medicineBallRadius
                    medicineBall?.node.simdOrientation = simd_quatf(angle: angle, axis: [0,0,1])
                } else {
                    medicineBall?.node.simdOrientation = load == .medicineBall ? joints[22].simdOrientation : simd_quatf()
                }
            } else if let medicineBall {
                medicineBall.node.removeFromParentNode()
                self.medicineBall = nil
            }
            rail.isHidden = !input.motion.supported
            if !rail.isHidden { rail.simdPosition = [pose.railX, 0, 0.15] }
            let transforms = input.motion.kettlebells(for: pose)
            wideBell.isHidden = !load.usesWideBell || transforms.isEmpty
            if !wideBell.isHidden, let transform = transforms.first { wideBell.simdTransform = transform }
            for (i, bell) in bells.enumerated() {
                bell.isHidden = load.usesWideBell || i >= transforms.count
                if !bell.isHidden { bell.simdTransform = transforms[i] }
            }
            if load == .chopTrace && pose.weight != nil {
                trace(input)
                for (i, node) in path.enumerated() {
                    let delta = (input.progress - 0.24) / 0.44 - Double(i) / 32
                    node.opacity = max(0, 0.9 - abs(delta) * 2) * min(1, max(0,Double(22-i)/6))
                }
            } else if !path.isEmpty {
                path.forEach { $0.removeFromParentNode() }
                path.removeAll()
                lastSide = nil
            }
            let bars = input.motion.barTransforms(for: pose)
            let shape = input.motion.barShape
            if bars.count != barNodes.count || shape != barShape {
                barNodes.forEach { $0.removeFromParentNode() }
                barShape = shape
                barNodes = bars.map { _ in SCNNode.loadedBar(shape) }
                barNodes.forEach(scene.rootNode.addChildNode)
            }
            for (bar, node) in zip(bars, barNodes) {
                node.simdTransform = bar
            }
            track(input)
            updateShadows(pose, motion: input.motion)
            let (target, eye) = input.motion.camera(for: pose, orbit: input.orbit)
            rack?.update(eye: eye, target: target)
            if surface == .wall {
                // A rotation past the panel should still show the hands.
                let facing = simd_smoothstep(-0.2, 0.2, ExerciseMotion.wallZ - eye.z)
                support?.opacity = CGFloat(0.08 + 0.92 * facing)
            }
            camera.camera?.fieldOfView = input.motion.verticalFieldOfView(aspect: input.aspect, orbit: input.orbit)
            camera.simdPosition = eye
            camera.look(at: SCNVector3(target), up: SCNVector3(0,1,0), localFront: SCNVector3(0,0,-1))
        }
    }
}
