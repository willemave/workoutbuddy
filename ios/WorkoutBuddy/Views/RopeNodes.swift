import SceneKit
#if canImport(UIKit)
import WorkoutCore
#endif

private typealias Point = SIMD3<Float>

@MainActor extension SCNNode {
    static func jumpRope() -> SCNNode {
        typealias Rope = ExerciseMotion.JumpRope
        let node = SCNNode()
        let path = Rope.path
        let sides = 10
        var vertices = [Point]()
        var normals = [Point]()
        var indices = [UInt16]()
        let binormal = Point(0, 0, 1)
        for row in path.indices {
            let tangent = simd_normalize(path[min(row + 1, path.count - 1)] - path[max(row - 1, 0)])
            let radial = simd_cross(binormal, tangent)
            for j in 0..<sides {
                let angle = 2 * Float.pi * Float(j) / Float(sides)
                let normal = radial * cos(angle) + binormal * sin(angle)
                normals.append(normal)
                vertices.append(path[row] + Rope.radius * normal)
                if row + 1 < path.count {
                    let a = UInt16(row * sides + j), b = UInt16(row * sides + (j + 1) % sides)
                    let step = UInt16(sides)
                    indices += [a, b, a + step, b, b + step, a + step]
                }
            }
        }
        let shape = SCNGeometry(sources: [equipmentSource(vertices, .vertex), equipmentSource(normals, .normal)],
                                elements: [SCNGeometryElement(indices: indices, primitiveType: .triangles)])
        let accent = StageColor(red: 1, green: 0.65, blue: 0.18, alpha: 1)
        shape.materials = [SCNMaterial()]
        _ = node.part(shape, at: .zero, color: accent)
        shape.firstMaterial?.emission.contents = StageColor(red: 0.35, green: 0.16, blue: 0.04, alpha: 1)
        for sign: Float in [-1, 1] {
            let axis = Point(sign, 0, 0)
            let end = axis * (Rope.gripX + Rope.halfGrip)
            node.bar(from: axis * (Rope.gripX - Rope.halfGrip), to: end - axis * 0.016,
                     radius: CGFloat(Rope.gripRadius), color: .darkGray)
            node.bar(from: end - axis * 0.016, to: end, radius: CGFloat(Rope.gripRadius), color: accent)
        }
        return node
    }
}

@MainActor final class RopeNodes {
    let root = SCNNode()
    private let ends = [End(), End()]

    init() {
        for end in ends { root.addChildNode(end.node) }
    }

    func update(_ ropes: [BattleRope]) {
        for (end, rope) in zip(ends, ropes) { end.update(rope) }
    }

    @MainActor private final class End {
        let node = SCNNode()
        let handle = SCNNode()
        let knots = (0...BattleRope.segments).map { _ in SCNNode() }

        init() {
            node.addChildNode(handle)
            let grip = Point(0, BattleRope.halfGrip, 0)
            handle.bar(from: -grip, to: grip, radius: 0.016, color: .darkGray)
            let tape = StageColor(red: 1, green: 0.57, blue: 0.16, alpha: 1)
            for end in [grip, -grip] {
                handle.bar(from: 0.85 * end, to: end, radius: 0.019, color: tape)
            }
            _ = handle.part(SCNSphere(radius: 0.019), at: grip, color: tape)
            knots.forEach(node.addChildNode)
            let rope = SCNNode(geometry: braid.geometry)
            rope.skinner = SCNSkinner(baseGeometry: braid.geometry, bones: knots,
                                     boneInverseBindTransforms: braid.bind,
                                     boneWeights: braid.weights, boneIndices: braid.bones)
            rope.boundingBox = (SCNVector3(-2, -0.1, -6.5), SCNVector3(2, 2.6, 6.5))
            node.addChildNode(rope)
        }

        func update(_ rope: BattleRope) {
            handle.simdPosition = rope.hand
            handle.simdOrientation = simd_quatf(from: [0, 1, 0], to: rope.axis)
            for i in knots.indices {
                let before = rope.path[max(i - 1, 0)]
                let after = rope.path[min(i + 1, BattleRope.segments)]
                let tangent = simd_normalize(after - before)
                let up = simd_normalize(simd_cross(tangent, Point(1, 0, 0)))
                let frame = simd_float3x3(simd_cross(up, tangent), up, tangent)
                knots[i].simdOrientation = simd_quatf(frame)
                knots[i].simdPosition = rope.path[i]
            }
        }
    }

    // One continuous sleeve. Only the knot frames change during playback.
    private static let braid = Braid()

    private struct Braid {
        let geometry: SCNGeometry
        let weights, bones: SCNGeometrySource
        let bind: [NSValue]

        init() {
            let sides = 16
            let rings = BattleRope.segments * 4
            var vertices = [Point](), normals = [Point](), colors = [SIMD4<Float>]()
            var indices = [UInt16](), joints = [SIMD4<UInt16>](), blend = [SIMD4<Float>]()
            for row in 0...rings {
                let knot = min(row / 4, BattleRope.segments - 1)
                let t = Float(row) / 4 - Float(knot)
                let fade = min(1, Float(rings - row) / 32)
                for column in 0..<sides {
                    let angle = 2 * Float.pi * Float(column) / Float(sides)
                    let normal = Point(cos(angle), sin(angle), 0)
                    let strand = cos(angle * 4 - Float(row) * 1.6)
                    let center = Point(0, 0, Float(row) * BattleRope.spacing / 4)
                    vertices.append(center + normal * (BattleRope.radius + 0.0006 * strand))
                    normals.append(normal)
                    let color = Point(0.32, 0.18, 0.07) * (1 + 0.34 * strand)
                    colors.append(SIMD4(color * fade * fade, 1))
                    joints.append([UInt16(knot), UInt16(knot + 1), 0, 0])
                    blend.append([1 - t, t, 0, 0])
                    if row < rings {
                        let a = UInt16(row * sides + column)
                        let b = UInt16(row * sides + (column + 1) % sides)
                        let next = UInt16(sides)
                        indices += [a, b, a + next, b, b + next, a + next]
                    }
                }
            }
            let faces = SCNGeometryElement(indices: indices, primitiveType: .triangles)
            geometry = SCNGeometry(sources: [equipmentSource(vertices, .vertex), equipmentSource(normals, .normal),
                                             equipmentSource(colors, .color)], elements: [faces])
            let material = SCNMaterial()
            material.lightingModel = .physicallyBased
            material.roughness.contents = 0.86
            material.blendMode = .alpha
            geometry.materials = [material]
            weights = equipmentSource(blend, .boneWeights)
            bones = equipmentSource(joints, .boneIndices)
            bind = (0...BattleRope.segments).map { i in
                let z = -Float(i) * BattleRope.spacing
                return NSValue(scnMatrix4: SCNMatrix4MakeTranslation(0, 0, SCNFloat(z)))
            }
        }
    }
}
