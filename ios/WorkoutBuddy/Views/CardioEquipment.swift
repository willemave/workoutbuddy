import SceneKit
#if canImport(UIKit)
import UIKit
import WorkoutCore
#endif

private typealias Point = SIMD3<Float>
private typealias Rower = ExerciseMotion.Rower

@MainActor private enum Finish {
    static let frame = StageColor(red: 0.23, green: 0.27, blue: 0.34, alpha: 1)
    static let rubber = StageColor(red: 0.13, green: 0.16, blue: 0.21, alpha: 1)
    static let steel = StageColor(red: 0.57, green: 0.63, blue: 0.68, alpha: 1)
    static let accent = StageColor(red: 0.99, green: 0.37, blue: 0.09, alpha: 1)
}

@MainActor private extension SCNNode {
    func axle(at center: Point, radius: CGFloat, length: CGFloat, color: StageColor) {
        let cylinder = SCNCylinder(radius: radius, height: length)
        cylinder.radialSegmentCount = 48
        part(cylinder, at: center, color: color).simdEulerAngles.z = .pi / 2
    }

    func stabilizers(at feet: [Float]) {
        for z in feet {
            axle(at: [0, 0.034, z], radius: 0.026, length: 0.575, color: Finish.frame)
            for sign: Float in [-1, 1] {
                axle(at: [sign * 0.27, 0.034, z], radius: 0.034, length: 0.07, color: Finish.rubber)
            }
        }
    }
}

@MainActor struct RowerNodes {
    let root = SCNNode()
    private let frame = SCNNode()
    private let seat = SCNNode()
    private let handle = SCNNode()
    private let cable = SCNNode(geometry: SCNCylinder(radius: 0.004, height: 1))

    init() {
        for node in [frame, seat, handle, cable] { root.addChildNode(node) }
        cable.geometry?.firstMaterial?.diffuse.contents = Finish.steel
        buildRail()
        buildHousing()
        buildMonitor()
        handle.axle(at: .zero, radius: 0.012, length: 0.53, color: Finish.steel)
        for sign: Float in [-1, 1] {
            handle.axle(at: [sign * 0.207, 0, 0], radius: 0.016, length: 0.131, color: Finish.rubber)
            handle.axle(at: [sign * 0.14, 0, 0], radius: 0.017, length: 0.009, color: Finish.accent)
            addStretcher(sign)
        }
    }

    private func buildRail() {
        frame.stabilizers(at: Rower.feet)
        frame.block([0.09, 0.08, 1.54], at: [0, 0.23, -0.48], Finish.frame)
        frame.block([0.065, 0.012, 1.14], at: [0, 0.273, -0.67], Finish.steel)
        frame.block([0.088, 0.20, 0.078], at: [0, 0.13, -1.16], Finish.frame)
        frame.bar(from: [0, 0.23, 0.18], to: [0, 0.48, 0.73], radius: 0.079, color: Finish.frame)
        frame.bar(from: [0, 0.034, 0.73], to: Rower.hub, radius: 0.049, color: Finish.frame)
        seat.block([0.116, 0.046, 0.158], at: [0, -0.062, 0], Finish.frame)
        seat.block([0.315, 0.048, 0.246], at: [0, -0.024, 0], Finish.rubber, corner: 0.023)
    }

    private func buildHousing() {
        frame.axle(at: Rower.hub, radius: 0.274, length: 0.156, color: Finish.frame)
        frame.axle(at: Rower.hub, radius: 0.233, length: 0.161, color: Finish.steel)
        frame.axle(at: Rower.hub, radius: 0.226, length: 0.166, color: Finish.rubber)
        for i in 0..<16 {
            let angle = Float(i) * .pi / 8
            let center = Rower.hub + [0, 0.147 * cos(angle), 0.147 * sin(angle)]
            let vane = frame.block([0.178, 0.16, 0.014], at: center, Finish.frame)
            vane.simdEulerAngles.x = angle + 0.24
        }
        frame.axle(at: Rower.hub, radius: 0.079, length: 0.182, color: Finish.frame)
        frame.axle(at: Rower.hub, radius: 0.042, length: 0.188, color: Finish.rubber)
        frame.axle(at: Rower.hub, radius: 0.017, length: 0.199, color: Finish.steel)
        frame.block([0.078, 0.06, 0.32], at: Rower.guide + [0, 0, 0.16], Finish.frame)
    }

    private func buildMonitor() {
        frame.bar(from: Rower.hub, to: [0, 0.92, 0.55], radius: 0.018, color: Finish.steel)
        frame.bar(from: [0, 0.92, 0.55], to: [0, 1, 0.41], radius: 0.018, color: Finish.steel)
        let console = frame.block([0.154, 0.18, 0.042], at: [0, 1, 0.41], Finish.frame, corner: 0.016)
        console.simdEulerAngles.x = 0.24
        console.block([0.124, 0.092, 0.006], at: [0, 0.019, -0.021], Finish.steel, corner: 0.002)
        console.block([0.04, 0.011, 0.006], at: [0, -0.056, -0.021], Finish.accent, corner: 0.002)
    }

    private func addStretcher(_ sign: Float) {
        let plate = SCNNode()
        plate.simdPosition = Rower.foot * [sign, 1, 1]
        plate.simdEulerAngles.x = -Rower.angle
        plate.block([0.134, 0.024, 0.323], at: [0, -0.012, -0.077], Finish.frame)
        plate.block([0.126, 0.049, 0.014], at: [0, 0.016, -0.232], Finish.rubber)
        plate.block([0.053, 0.007, 0.026], at: [0, 0.071, 0.02], Finish.rubber, corner: 0.002)
        for side: Float in [-1, 1] {
            let strap = plate.block([0.042, 0.007, 0.026], at: [side * 0.041, 0.056, 0.02],
                                    Finish.rubber, corner: 0.002)
            strap.simdEulerAngles.z = -side * 0.67
            plate.block([0.01, 0.05, 0.026], at: [side * 0.057, 0.023, 0.02], Finish.rubber)
        }
        frame.addChildNode(plate)
    }

    func update(_ pose: AthletePose) {
        seat.simdPosition = [0, Rower.seatHeight, Float(pose.pelvis.z)]
        let grip = Rower.handle(pose)
        handle.simdPosition = grip
        let span = Rower.guide - grip
        cable.simdScale = [1, simd_length(span), 1]
        cable.simdEulerAngles.x = atan2(span.z, span.y)
        cable.simdPosition = (Rower.guide + grip) * 0.5
    }
}

private typealias Bike = ExerciseMotion.Bike

@MainActor struct BikeNodes {
    let root = SCNNode()
    private let frame = SCNNode()
    private let wheel = SCNNode()
    private let crank = SCNNode()
    private let pedals = [SCNNode(), SCNNode()]
    private let handles: [Handle]

    init(fan: Bool) {
        handles = fan ? [Handle(sign: -1), Handle(sign: 1)] : []
        for node in [frame, wheel, crank] + pedals { root.addChildNode(node) }
        for handle in handles {
            root.addChildNode(handle.lever)
            root.addChildNode(handle.rod)
        }
        buildFrame()
        buildWheel(fan: fan)
        buildPedals()
        if !fan { buildBars() }
    }

    private func buildFrame() {
        frame.stabilizers(at: Bike.feet)
        frame.block([0.063, 0.058, 1.12], at: [0, 0.060, 0.08], Finish.frame)
        frame.bar(from: [0, 0.06, 0.072], to: [0, 0.68, -0.104], radius: 0.036, color: Finish.frame)
        frame.bar(from: [0, 0.68, -0.104], to: [0, 0.858, -0.153], radius: 0.024, color: Finish.steel)
        frame.bar(from: [0, 0.06, -0.36], to: [0, 0.557, -0.069], radius: 0.025, color: Finish.frame)
        frame.block([0.061, 0.048, 0.156], at: [0, 0.851, -0.195], Finish.frame)
        let saddle = frame.part(SCNSphere(radius: 1), at: Bike.saddle, color: Finish.rubber)
        saddle.simdScale = Bike.padding
        let nose = frame.part(SCNSphere(radius: 1), at: [0, 0.903, -0.155], color: Finish.rubber)
        nose.simdScale = [0.022, 0.023, 0.115]
        frame.bar(from: Bike.hub, to: Bike.pivot, radius: 0.026, color: Finish.frame)
        frame.bar(from: [0, 0.06, 0.63], to: Bike.pivot, radius: 0.026, color: Finish.frame)
        frame.bar(from: Bike.pivot, to: [0, 1.06, 0.565], radius: 0.027, color: Finish.frame)
        let monitor = frame.block([0.133, 0.108, 0.04], at: [0, 1.195, 0.586], Finish.frame)
        monitor.simdEulerAngles.x = 0.48
        monitor.block([0.108, 0.08, 0.01], at: [0, 0, -0.022], Finish.rubber)
        frame.bar(from: [0, 1.06, 0.565], to: [0, 1.194, 0.592], radius: 0.016, color: Finish.steel)
    }

    private func buildWheel(fan: Bool) {
        let radius: Float = fan ? 0.31 : 0.211
        wheel.simdPosition = Bike.pivot
        let rim = SCNTorus(ringRadius: CGFloat(radius), pipeRadius: 0.014)
        rim.ringSegmentCount = 60
        frame.part(rim, at: Bike.pivot, color: Finish.frame).simdEulerAngles.z = .pi / 2
        if !fan {
            frame.axle(at: Bike.pivot, radius: 0.195, length: 0.089, color: Finish.rubber)
        }
        // Each rotor turns between the narrow frame strut and the connecting rod.
        let x: Float = fan ? 0.033 : 0.051
        // At sprint pace the wheel turns more than four times per second.
        // Keep the blade pattern below 15 Hz to avoid reversal at 30 fps.
        let blades = 3
        for sign: Float in [-1, 1] {
            let ring = SCNTorus(ringRadius: CGFloat(radius - 0.012), pipeRadius: 0.004)
            let center = Point(sign * x, 0, 0)
            frame.part(ring, at: Bike.pivot + center, color: Finish.steel).simdEulerAngles.z = .pi / 2
            let rotor = SCNTorus(ringRadius: 0.0615, pipeRadius: 0.0049)
            rotor.ringSegmentCount = 48
            wheel.part(rotor, at: center, color: Finish.frame).simdEulerAngles.z = .pi / 2
            for i in 0..<blades {
                let angle = Float(i) * 2 * .pi / Float(blades)
                let blade = wheel.block([0.008, radius - 0.089, fan ? 0.096 : 0.044],
                                        at: center + [0, cos(angle), sin(angle)] * (radius / 2 + 0.018),
                                        Finish.frame, corner: 0.003)
                blade.simdEulerAngles.x = angle + 0.18
            }
        }
        frame.axle(at: Bike.pivot, radius: 0.056, length: 0.114, color: Finish.frame)
        frame.axle(at: Bike.pivot, radius: 0.02, length: fan ? 0.687 : 0.124, color: Finish.steel)
    }

    private func buildPedals() {
        crank.simdPosition = Bike.hub
        crank.axle(at: .zero, radius: 0.093, length: 0.075, color: Finish.rubber)
        crank.axle(at: .zero, radius: 0.029, length: 0.148, color: Finish.steel)
        for (index, sign) in [Float(-1), 1].enumerated() {
            crank.block([0.015, 0.193, 0.028], at: [sign * 0.066, sign * 0.085, 0], Finish.frame)
            crank.axle(at: [sign * 0.099, sign * 0.17, 0], radius: 0.008, length: 0.081, color: Finish.steel)
            pedals[index].block([0.104, 0.025, 0.094], at: .zero, Finish.rubber)
            pedals[index].block([0.003, 0.008, 0.064], at: [sign * 0.052, 0, 0], Finish.accent)
        }
    }

    private func buildBars() {
        frame.axle(at: [0, 1.135, 0.565], radius: 0.014, length: 0.586, color: Finish.frame)
        for sign: Float in [-1, 1] {
            frame.axle(at: [sign * 0.225, 1.135, 0.565], radius: 0.016, length: 0.142, color: Finish.rubber)
        }
    }

    @MainActor private struct Handle {
        let lever = SCNNode()
        let rod = SCNNode()
        let sign: Float

        init(sign: Float) {
            self.sign = sign
            lever.simdPosition = Bike.pivot
            let top = Point(sign * 0.327, Bike.handle.y, 0)
            lever.bar(from: [top.x, -0.18, 0], to: top, radius: 0.017, color: Finish.frame)
            lever.bar(from: top, to: top + [0, 0, Bike.handle.z], radius: 0.017, color: Finish.frame)
            lever.axle(at: Bike.handle + [sign * 0.25, 0, 0], radius: 0.014, length: 0.18, color: Finish.frame)
            lever.axle(at: Bike.handle + [sign * 0.242, 0, 0], radius: 0.016, length: 0.146, color: Finish.rubber)
            lever.axle(at: Bike.handle + [sign * 0.167, 0, 0], radius: 0.017, length: 0.009, color: Finish.accent)
            lever.axle(at: [sign * 0.19, -0.18, 0], radius: 0.009, length: 0.29, color: Finish.steel)
            rod.block([0.014, 0.018, 0.63], at: .zero, Finish.steel)
            rod.axle(at: [0, 0, -0.315], radius: 0.014, length: 0.024, color: Finish.frame)
        }

        func update(_ drive: Bike.Drive) {
            lever.simdEulerAngles.x = drive.angle
            let span = drive.end - drive.pin
            rod.simdPosition = (drive.pin + drive.end) / 2 + [sign * 0.049, 0, 0]
            rod.simdEulerAngles.x = atan2(-span.y, span.z)
        }
    }

    func update(_ pose: AthletePose) {
        for (index, side) in pose.sides.enumerated() {
            let pedal = Bike.Pedal(side)
            pedals[index].simdPosition = pedal.center
            pedals[index].simdEulerAngles.x = pedal.pitch
            if index == 1 {
                crank.simdEulerAngles.x = pedal.phase
                wheel.simdEulerAngles.x = 3 * pedal.phase
            }
            if !handles.isEmpty {
                handles[index].update(Bike.Drive(side, phase: pedal.phase))
            }
        }
    }
}
