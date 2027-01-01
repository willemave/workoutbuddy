import Testing
import simd
@testable import WorkoutCore

private let measured = ExerciseMotion.library.filter { ["push-up", "bent-over-row", "reverse-lunge", "bodyweight-squat", "squat", "wood-chop"].contains($0.key) }
private let cardio: Set<String> = [
    "cross-punch",
    "double-punch",
    "fast-feet",
    "front-kick",
    "high-knee",
    "high-knee-march",
    "jog",
    "jog-in-place",
    "jump-squat",
    "jumping-jack",
    "knee-drive",
    "lateral-shuffle",
    "mountain-climber",
    "overhead-punch",
    "pivot-punch",
    "punch",
    "side-kick",
    "side-step",
    "skater",
    "skater-step",
    "squat-to-overhead-reach",
    "step-jack",
    "step-touch"
]


@Test func bundledMotionContactAndReach() throws {
    let motions = measured
    #expect(Set(motions.keys) == ["bent-over-row", "push-up", "squat", "bodyweight-squat", "wood-chop", "reverse-lunge"])
    #expect(ExerciseMotion.library["plank"] != nil)
    for (name, motion) in motions {
        var maxError = 0.0
        var lowest = 1.0
        let first = motion.pose(at: 0)
        for mirrored in [true, false] {
            for frame in 0...120 {
                let pose = motion.pose(at: Double(frame) / 120, mirrored: mirrored)
                for (index, side) in pose.sides.enumerated() {
                    maxError = max(maxError, abs(simd_distance(side.hip, side.knee) - 0.43),
                                   abs(simd_distance(side.knee, side.ankle) - 0.43),
                                   abs(simd_distance(side.shoulder, side.elbow) - 0.30),
                                   abs(simd_distance(side.elbow, side.wrist) - 0.28))
                    lowest = min(lowest, side.knee.y - 0.057, side.toe.y - 0.036, side.wrist.y - 0.04)
                    if name == "push-up" {
                        #expect(side.wrist == first.sides[index].wrist)
                    }
                    if name == "wood-chop" {
                        let weight = try #require(pose.weight)
                        #expect(abs(simd_distance(side.fingers, weight) - 0.052) < 0.0001)
                    }
                    if frame == 120 {
                        #expect(simd_distance(side.wrist, first.sides[index].wrist) < 0.001)
                    }
                }
                #expect(pose.sides.contains { abs($0.toe.y - 0.036) < 0.001 })
            }
        }
        #expect(maxError < 0.001, "\(name) segment error \(maxError)")
        #expect(lowest > -0.001, "\(name) clearance \(lowest)")
    }
}

@Test func playbackHonoursCadenceAndPausedEndpoints() throws {
    let stride = try #require(ExerciseMotion.library["fast-feet"])
    let opposite = stride.playhead(after: stride.duration)
    #expect(opposite.progress == 0 && opposite.mirrored)
    let next = stride.playhead(after: stride.duration * 2.25)
    #expect(abs(next.progress - 0.25) < 1e-8 && !next.mirrored)
    for mirrored in [false, true] {
        let scrubbed = stride.playhead(after: 0, from: (1, mirrored))
        #expect(scrubbed.progress == 1 && scrubbed.mirrored == mirrored)
        let resumed = stride.playhead(after: stride.duration / 2, from: scrubbed)
        #expect(abs(resumed.progress - 0.5) < 1e-8 && resumed.mirrored != mirrored)
    }
    let jump = try #require(ExerciseMotion.library["jump-squat"])
    let landing = jump.playhead(after: jump.duration * 0.25, from: (0.875, false))
    #expect(abs(landing.progress - 0.125) < 1e-8 && !landing.mirrored)
}

@Test func rapidRepsKeepOneReadableCueAndEveryPausedStop() throws {
    let fast = try #require(ExerciseMotion.library["fast-feet"])
    #expect(Set(fast.stops.map { fast.cue(at: $0, playing: true) }).count == 1)
    for motion in ExerciseMotion.library.values {
        #expect(motion.stops.map { motion.cue(at: $0, playing: false) } == motion.cues)
        if motion.duration >= 3.2 {
            let live = motion.stops.map { motion.cue(at: $0, playing: true) }
            #expect(live == motion.cues, "\(motion.id) should show all four phases")
        }
    }
}

@Test func handBandsFollowBothGripsThroughEachPullAndReturn() throws {
    let tabletop = ["abdominal-exercise", "dead-bug-to-leg-raise"]
    let cases = ["band-pull-apart", "external-rotation", "pull-apart", "side-lunge-pull-apart",
                 "step-back-pull-apart", "chest-pull"] + tabletop
    for id in cases {
        let motion = try #require(ExerciseMotion.library[id])
        var gear = ["Resistance Band"]
        if id == "pull-apart" { gear.append("Chair") }
        if tabletop.contains(id) { gear.append("Mat") }
        #expect(motion.demoEquipment == gear)
        let rest = try #require(motion.handBand(for: motion.pose(at: 0)))
        var maximum: Float = 0
        for tick in 0...48 {
            let pose = motion.pose(at: Double(tick) / 48, mirrored: motion.alternating)
            let band = try #require(motion.handBand(for: pose))
            #expect(band.span >= rest.span - 0.001 && band.span <= 4 * rest.span)
            maximum = max(maximum, band.span)
            for (hand, grip) in zip(pose.sides, band.grips) {
                #expect(hand.hand == .handle)
                let along = simd_normalize(grip.exit - grip.tail)
                let offset = SIMD3<Float>(hand.fingers) - grip.tail
                #expect(simd_length(simd_cross(along, offset)) < 0.001)
                #expect(simd_dot(offset, along) > 0.04)
                #expect(simd_distance(SIMD3<Float>(hand.fingers), grip.exit) < 0.08)
            }
        }
        let end = try #require(motion.handBand(for: motion.pose(at: 1)))
        #expect(abs(end.span - rest.span) < 0.001)
        let isometric = id == "chest-pull" || tabletop.contains(id)
        let expectedStretch: ClosedRange<Float> = isometric ? 0.99...1.01 : 2...4
        #expect(expectedStretch.contains(maximum / rest.span))
    }
}


@Test func resistanceTubesStayUnderTheWorkingFoot() throws {
    for key in ["squat-to-overhead-press", "lunge-with-biceps-curl", "stationary-lunge-and-curl",
                "arm-raise", "shoulder-raise", "row-and-triceps-kickback"] {
        let motion = try #require(ExerciseMotion.library[key])
        #expect(motion.demoEquipment == ["Resistance Band"])
        let start = try #require(motion.resistanceTube(for: motion.pose(at: 0)))
        let bothFeet = key == "squat-to-overhead-press"
        #expect((start.floorSpan != nil) == bothFeet)
        #expect(start.ends.count == 2)
        var lengths = [[Float](), [Float]()]
        for tick in 0...48 {
            let pose = motion.pose(at: Double(tick) / 48)
            let tube = try #require(motion.resistanceTube(for: pose))
            for (i, end) in tube.ends.enumerated() {
                let ankle = SIMD3<Float>(pose.sides[bothFeet ? i : 0].ankle)
                #expect(abs(end.exit.x - ankle.x) < 0.06)
                #expect(end.exit.y == ExerciseMotion.ResistanceTube.radius)
                #expect(simd_distance(end.exit, start.ends[i].exit) < 0.001)
                #expect(end.handle.center == SIMD3<Float>(pose.sides[i].fingers))
                #expect(abs(simd_dot(end.handle.axis, end.exit - end.handle.center)) < 0.001)
                lengths[i].append(simd_distance(end.handle.fork, end.exit))
            }
        }
        for side in lengths {
            let shortest = try #require(side.min())
            let longest = try #require(side.max())
            #expect(longest - shortest > 0.2)
        }
    }
}

@Test func suspensionHandlesMeetBothHandsAndTurnWithTheGrip() throws {
    let motion = try #require(ExerciseMotion.library["trx-high-row-to-biceps-curl"])
    let start = try #require(motion.suspension(for: motion.pose(at: 0)))
    let length = simd_distance(start.junction, start.handles[0].fork)
    for tick in 0...120 {
        let pose = motion.pose(at: Double(tick) / 120)
        let trainer = try #require(motion.suspension(for: pose))
        #expect(trainer.anchor == start.anchor)
        #expect(trainer.handles.count == 2)
        for (handle, hand) in zip(trainer.handles, pose.sides) {
            #expect(handle.center == SIMD3<Float>(hand.fingers))
            #expect(abs(simd_distance(handle.fork, trainer.junction) - length) < 0.001)
            #expect(abs(simd_dot(handle.axis, trainer.junction - handle.center)) < 0.001)
        }
    }
    let row = try #require(motion.suspension(for: motion.pose(at: 0.25)))
    let curl = try #require(motion.suspension(for: motion.pose(at: 0.75)))
    #expect(row.handles[1].axis.x < -0.8)
    #expect(curl.handles[1].axis.x > 0.8)
}

@Test func openPalmsStayInsideTheFabricLoopsThroughoutTheRow() throws {
    let motion = try #require(ExerciseMotion.library["teaser-row-to-rotation"])
    #expect(motion.demoEquipment == ["TRX", "Mat"])
    let start = try #require(motion.suspension(for: motion.pose(at: 0)))
    let length = simd_distance(start.junction, start.handles[0].center)
    for mirror in [false, true] {
        for tick in 0...48 {
            let pose = motion.pose(at: Double(tick) / 48, mirrored: mirror)
            let trainer = try #require(motion.suspension(for: pose))
            #expect(trainer.loop == .palm)
            #expect(trainer.handles.count == 2)
            for (handle, side) in zip(trainer.handles, pose.sides) {
                #expect(side.hand == .open(.articulated))
                let loop = try #require(handle.loopTransform)
                let wrist = SIMD3<Float>(side.wrist)
                let fingers = SIMD3<Float>(side.fingers)
                let bottom = try #require(ExerciseMotion.StrapLoop.palm.path.map { (loop * SIMD4($0, 1)).y }.min())
                #expect(simd_distance(loop.columns.3, SIMD4(fingers, 1)) < 0.0001)
                #expect(bottom < wrist.y)
                #expect(handle.center.y > wrist.y + 0.09)
                let pull = trainer.junction - handle.center
                #expect(abs(simd_length(pull) - length) < 0.0001)
                #expect(abs(simd_dot(pull, handle.axis)) < 0.0001)
            }
        }
    }
}


@Test func ankleCradlesFollowTheShoesThroughUnequalLegTravel() throws {
    let motion = try #require(ExerciseMotion.library["glute-bridge-with-hamstring-curl"])
    #expect(motion.demoEquipment == ["TRX", "Mat"])
    for mirror in [false, true] {
        let first = try #require(motion.suspension(for: motion.pose(at: 0, mirrored: mirror)))
        let length = simd_distance(first.anchor, first.junction)
        let line = simd_distance(first.junction, first.handles[0].fork)
        for tick in 0...48 {
            let pose = motion.pose(at: Double(tick) / 48, mirrored: mirror)
            let trainer = try #require(motion.suspension(for: pose))
            #expect(trainer.anchor == first.anchor)
            #expect(abs(simd_distance(trainer.anchor, trainer.junction) - length) < 0.0001)
            for (handle, foot) in zip(trainer.handles, pose.sides) {
                let shoe = try #require(handle.loopTransform)
                #expect(simd_distance(shoe.columns.3, SIMD4(SIMD3<Float>(foot.ankle), 1)) < 0.0001)
                #expect(abs(simd_distance(handle.fork, trainer.junction) - line) < 0.0001)
                #expect(simd_distance(handle.center, SIMD3<Float>(foot.toe)) < 0.08)
                #expect(abs(simd_dot(handle.axis, trainer.junction - handle.center)) < 0.0001)
            }
        }
        let pulled = try #require(motion.suspension(for: motion.pose(at: 0.5, mirrored: mirror)))
        let change = zip(first.handles, pulled.handles).map { $0.center.z - $1.center.z }
        #expect(change[mirror ? 1 : 0] > 0.17)
        #expect(abs(change[mirror ? 0 : 1]) < 0.02)
    }
}

@Test func suspendedLungeLoadsOneLoopAndKeepsTheOtherShoePlanted() throws {
    let motion = try #require(ExerciseMotion.library["lunge"])
    #expect(motion.demoEquipment == ["TRX"])
    let bottom = motion.pose(at: 0)
    let first = try #require(motion.suspension(for: bottom))
    #expect(first.handles.count == 1)
    #expect(bottom.sides[0].knee.y < 0.06)
    #expect(motion.pose(at: 0.5).pelvis.y - bottom.pelvis.y > 0.40)
    let length = simd_distance(first.anchor, first.handles[0].center)
    for tick in 0...48 {
        let pose = motion.pose(at: Double(tick) / 48)
        let rig = try #require(motion.suspension(for: pose))
        let handle = try #require(rig.handles.first)
        let shoe = try #require(handle.loopTransform)
        #expect(rig.anchor == first.anchor)
        #expect(abs(simd_distance(rig.anchor, handle.center) - length) < 0.0001)
        #expect(simd_distance(shoe.columns.3, SIMD4(SIMD3<Float>(pose.sides[0].ankle), 1)) < 0.0001)
        #expect(simd_distance(bottom.sides[1].ankle, pose.sides[1].ankle) < 0.0001)
        #expect(simd_distance(bottom.sides[1].toe, pose.sides[1].toe) < 0.0001)
    }
}

@Test func suspendedPikeFoldsAtTheHipsWithBothShoesHeldAcrossTheInstep() throws {
    let pike = try #require(ExerciseMotion.library["trx-pike"])
    #expect(pike.demoEquipment == ["TRX", "Mat"])
    let start = pike.pose(at: 0)
    let folded = pike.pose(at: 0.5)
    #expect(folded.pelvis.y - start.pelvis.y > 0.42)
    let trainer = try #require(pike.suspension(for: folded))
    let loop = try #require(trainer.loop)
    let middle = loop.path[loop.path.count / 2]
    #expect(middle.y > 0 && middle.z > 0.06)
    for (i, leg) in folded.sides.enumerated() {
        #expect(simd_distance(leg.wrist, start.sides[i].wrist) < 0.001)
        #expect(simd_distance(leg.ankle, leg.hip) > 0.857)
        let shin = simd_normalize(leg.ankle - leg.hip)
        let torso = simd_normalize(folded.chest - folded.pelvis)
        #expect(abs(simd_dot(shin, torso)) < 0.10)
        let grip = trainer.handles[i]
        let pull = simd_normalize(trainer.junction - grip.center)
        #expect(simd_dot(pull, SIMD3<Float>(leg.toe - leg.ankle)) < -0.12)
    }
}

@Test func legLoopStretchesAroundBothLegsAndReturnsToRest() throws {
    let walk = try #require(ExerciseMotion.library["lateral-band-walk"])
    #expect(walk.demoEquipment == ["Resistance Band"])
    let cases: [(String, ExerciseMotion.Prop)] = [
        ("clamshell", .thighBand), ("seated-hip-abduction", .thighBand), ("glute-bridge-abduction", .thighBand),
        ("bear-abduction", .thighBand), ("lateral-band-walk", .thighBand), ("side-tap", .thighBand),
        ("lateral-walk", .thighBand), ("abductor-pulse", .calfBand), ("banded-lateral-walk", .ankleBand),
        ("curtsy-lunge-to-lateral-leg-lift", .thighBand),
        ("squat-to-leg-abduction", .ankleBand), ("hip-abduction", .bandedHipDumbbell)
    ]
    for (id, expected) in cases {
        let clip = try #require(ExerciseMotion.library[id])
        #expect(clip.prop == expected)
        let band = try #require(clip.prop.legBand)
        func loop(_ phase: Double, _ mirror: Bool = false) -> [SIMD3<Float>] {
            let pose = clip.pose(at: phase, mirrored: mirror)
            return LegBand.points(band.transforms(AthleteRig.transforms(pose)))
        }
        let lengths = (0...48).map { step in
            let points = loop(Double(step) / 48)
            let first = LegBand.columns
            var length: Float = 0
            for i in 0..<first {
                length += simd_distance(points[first + i], points[first + (i + 1) % first])
            }
            return length
        }
        let shortest = try #require(lengths.min())
        let longest = try #require(lengths.max())
        #expect(shortest > 0.5)
        #expect(longest - shortest > 0.12)
        #expect(zip(loop(1), loop(0, clip.alternating)).allSatisfy { simd_distance($0, $1) < 0.0001 })
    }
}

@Test func jumpRopeCrossesUnderBothShoesOncePerHop() throws {
    typealias Rope = ExerciseMotion.JumpRope
    let length = zip(Rope.path, Rope.path.dropFirst()).reduce(Float(0)) { $0 + simd_distance($1.0, $1.1) }
    #expect(abs(length - 2.455) < 0.001)
    for key in ["jump-rope", "single-bounce"] {
        let motion = try #require(ExerciseMotion.library[key])
        #expect(motion.demoEquipment == ["Jump Rope"])
        let center = SIMD4(Rope.path[Rope.path.count / 2], 1)
        var passes = 0
        var previous: SIMD4<Float>?
        for frame in 0...240 {
            let pose = motion.pose(at: Double(frame) / 240)
            let turn = try #require(motion.jumpRopeTransform(for: pose))
            let tip = turn * center
            #expect(tip.y >= Rope.radius)
            for (hand, end) in zip(pose.sides, [Rope.path[0], Rope.path[Rope.path.count - 1]]) {
                let axis = SIMD3<Float>(try #require(hand.gripAxis))
                let exit = SIMD4(SIMD3<Float>(hand.fingers) + axis * Rope.halfGrip, 1)
                #expect(simd_distance(turn * SIMD4(end, 1), exit) < 0.001)
            }
            if let previous, previous.z > 0.16 && tip.z <= 0.16 {
                passes += 1
                #expect(pose.sides.allSatisfy { Float($0.toe.y) > tip.y + Rope.radius + 0.036 })
            }
            previous = tip
        }
        let apex = motion.pose(at: 0.5)
        let seek = try #require(motion.jumpRopeTransform(for: apex))
        #expect((seek * center).y < 0.018)
        let overhead = try #require(previous)
        #expect(overhead.y > Float(apex.head.y) + 0.15)
        #expect(passes == 1)
    }
    for key in ["ghost-rope", "rope-jump"] {
        let motion = try #require(ExerciseMotion.library[key])
        #expect(motion.demoEquipment == ["Bodyweight"])
        #expect(motion.jumpRopeTransform(for: motion.pose(at: 0.5)) == nil)
    }
}

@Test func ropeCrestsTravelFromEachGripAndSurviveSeeking() throws {
    let motion = try #require(ExerciseMotion.library["battle-rope-wave"])
    let samples = (0...120).map { motion.battleRopes(at: Double($0) / 120) }
    try #require(samples.allSatisfy { $0.count == 2 })
    #expect(motion.demoEquipment == ["Battle Ropes"])
    #expect(motion.battleRopes(at: 0.25)[0].path == samples[30][0].path)
    for side in 0...1 {
        let ropes = samples.map { $0[side] }
        let start = motion.pose(at: 0).sides[side]
        #expect(ropes[0].hand == SIMD3<Float>(start.fingers))
        #expect(ropes[0].path == ropes[120].path)
        // A metre along the rope the peak should arrive about 135 ms later.
        let handPeak = try #require(ropes.indices.max { ropes[$0].hand.y < ropes[$1].hand.y })
        let peak = try #require(ropes.indices.max { ropes[$0].path[11].y < ropes[$1].path[11].y })
        let lag = motion.duration * Double(peak - handPeak) / 120
        #expect((0.11...0.16).contains(lag))
        for rope in ropes {
            #expect(rope.path.allSatisfy { $0.y >= BattleRope.radius - 0.0001 })
            #expect(zip(rope.path, rope.path.dropFirst()).allSatisfy {
                abs(simd_distance($0, $1) - BattleRope.spacing) < 0.0001
            })
        }
    }
    let reverse = try #require(ExerciseMotion.library["battle-rope-reverse-alternating-wave"])
    let ropes = reverse.battleRopes(at: 0.25)
    #expect(ropes.count == 2)
    #expect(ropes.allSatisfy { $0.path[15].z < $0.hand.z - 1 })
}

@Test func wavesCarryThroughTheAlternatingThrow() throws {
    let motion = try #require(ExerciseMotion.library["battle-rope-grappler-throw"])
    for mirrored in [false, true] {
        let finish = motion.battleRopes(at: 1, mirrored: mirrored)
        let next = motion.battleRopes(at: 0, mirrored: !mirrored)
        try #require(finish.count == 2 && next.count == 2)
        for (a, b) in zip(finish, next) {
            #expect(zip(a.path, b.path).allSatisfy { simd_distance($0, $1) < 0.0001 })
        }
    }
}

@Test func rowerDrivesTheSeatBeforeThePullAndClearsTheKneesOnRecovery() throws {
    let motion = try #require(ExerciseMotion.library["rowing"])
    #expect(motion.surface == .rower)
    let start = motion.pose(at: 0)
    let drive = motion.pose(at: 0.18)
    let finish = motion.pose(at: 0.36)
    let recovery = motion.pose(at: 0.54)
    #expect(start.pelvis.z - drive.pelvis.z > 0.24)
    #expect(drive.pelvis.z - finish.pelvis.z > 0.08)
    #expect(abs(recovery.pelvis.z - finish.pelvis.z) < 0.012)
    #expect(start.chest.z > start.pelvis.z && finish.chest.z < finish.pelvis.z)
    for i in start.sides.indices {
        let leg = start.sides[i]
        #expect(abs(leg.knee.z - leg.ankle.z) < 0.01)
        #expect(leg.ankle.y - finish.sides[i].ankle.y > 0.06)
        #expect(simd_distance(drive.sides[i].shoulder, drive.sides[i].fingers) > 0.64)
        #expect(finish.sides[i].elbow.z < finish.sides[i].shoulder.z)
        #expect(recovery.sides[i].fingers.z > recovery.sides[i].knee.z + 0.12)
    }
    for i in 0...120 {
        let pose = motion.pose(at: Double(i) / 120)
        for (limb, planted) in zip(pose.sides, start.sides) {
            #expect(limb.hand == .handle)
            #expect(simd_distance(limb.toe, planted.toe) < 0.001)
            #expect(abs(Float(limb.fingers.y) - ExerciseMotion.Rower.handle(pose).y) < 0.001)
        }
    }
}

@Test func bothBikesKeepOpposedPedalsAndOnlyTheFanBikeMovesItsHandles() throws {
    typealias Bike = ExerciseMotion.Bike
    let fixed = try #require(ExerciseMotion.library["cycling"])
    let fan = try #require(ExerciseMotion.library["air-bike-ride"])
    #expect(fixed.surface == .bike)
    #expect(fan.surface == .airBike)
    let atRest = fixed.pose(at: 0)
    for i in 0...120 {
        let progress = Double(i) / 120
        let angle = Float(progress) * 2 * .pi
        let stroke = SIMD3<Float>(0.131, 0.17 * cos(angle), 0.17 * sin(angle))
        for motion in [fixed, fan] {
            let pose = motion.pose(at: progress)
            for (side, sign) in zip(pose.sides, [Float(-1), 1]) {
                #expect(side.hand == .handle)
                let pedal = Bike.Pedal(side)
                #expect(simd_distance(pedal.center, Bike.hub + sign * stroke) < 0.0003)
            }
        }
        for (hand, start) in zip(fixed.pose(at: progress).sides, atRest.sides) {
            #expect(simd_distance(hand.fingers, start.fingers) < 0.001)
        }
    }
    let top = fan.pose(at: 0).sides[1]
    let bottom = fan.pose(at: 0.5).sides[1]
    #expect(bottom.fingers.z - top.fingers.z > 0.35)
    // About 30 to 40 degrees of knee flexion at the bottom.
    #expect((0.808...0.832).contains(simd_distance(bottom.ankle, bottom.hip)))
}

@Test func fanBikeHandlesStayLinkedToTheCrankThroughChangesInSpeedAndPosture() throws {
    typealias Bike = ExerciseMotion.Bike
    // The crank takes longer to reach horizontal than to finish each downstroke.
    let sprint = try #require(ExerciseMotion.library["air-bike-sprint"])
    let first = Bike.Pedal(sprint.pose(at: 0.25).sides[1])
    let second = Bike.Pedal(sprint.pose(at: 0.75).sides[0])
    #expect(min(first.center.y, second.center.y) > Bike.hub.y + 0.005)
    for motion in ExerciseMotion.library.values where motion.surface == .airBike {
        for frame in 0...240 {
            let pose = motion.pose(at: Double(frame) / 240)
            let pedals = pose.sides.map(Bike.Pedal.init)
            #expect(simd_length(pedals[0].center + pedals[1].center - 2 * Bike.hub) < 0.0003)
            for (side, pedal) in zip(pose.sides, pedals) {
                #expect(side.hand == .handle)
                let crank = pedal.center - Bike.hub
                #expect(abs(hypot(crank.y, crank.z) - 0.17) < 0.0003)
                let drive = Bike.Drive(side, phase: pedal.phase)
                #expect(abs(simd_distance(drive.pin, drive.end) - 0.63) < 0.0003)
                let lever = SIMD3<Float>(side.fingers) - Bike.pivot
                #expect(abs(hypot(lever.y, lever.z) - simd_length(Bike.handle)) < 0.0003)
            }
        }
    }
}

@Test func barbellStartsOnBothPlatesAndFollowsBothHands() throws {
    let pull = try #require(ExerciseMotion.library["barbell-deadlift"])
    #expect(pull.demoEquipment == ["Barbell"])
    let bench = try #require(ExerciseMotion.library["bench-press"])
    #expect(bench.demoEquipment == ["Barbell", "Bench"])
    let shape = pull.barShape
    let start = try #require(pull.pose(at: 0).weight)
    #expect(abs(Float(start.y) - shape.halfHeight) < 0.001)
    #expect(abs(shape.radius - 0.225) < 0.0001)
    for motion in [pull, bench] {
        for stop in motion.stops {
            let pose = motion.pose(at: stop)
            let bars = motion.barTransforms(for: pose)
            try #require(bars.count == 1)
            for hand in pose.sides {
                let grip = bars[0].inverse * SIMD4(SIMD3<Float>(hand.fingers), 1)
                #expect(hypot(grip.x, grip.z) < 0.001)
                #expect(abs(grip.y) < shape.halfGrip - 0.055)
            }
        }
    }
}

@Test func floorSnatchChangesHandsAfterSettingBothPlatesDown() throws {
    let motion = try #require(ExerciseMotion.library["alternating-dumbbell-floor-snatch"])
    #expect(motion.demoEquipment == ["Dumbbell", "Mat"])
    let shape = motion.barShape
    let step = 2 * Float.pi / Float(shape.facets)
    let rest = try #require(motion.barTransforms(for: motion.pose(at: 0)).first)
    func sample(_ cycles: Double) throws -> (AthletePose, simd_float4x4) {
        let head = motion.playhead(after: cycles * motion.duration)
        let pose = motion.pose(at: head.progress, mirrored: head.mirrored)
        let bars = motion.barTransforms(for: pose)
        try #require(bars.count == 1)
        return (pose, bars[0])
    }
    for rep in 0...1 {
        let (lift, weight) = try sample(Double(rep) + 0.52)
        let hand = 1 - rep
        #expect(lift.sides.indices.filter { lift.sides[$0].hand == .handle } == [hand])
        #expect(weight[3].y > 2)
        #expect(simd_distance(weight[3], SIMD4(SIMD3<Float>(lift.sides[hand].fingers), 1)) < 0.001)
        for phase in [0, 0.05, 0.10, 0.90, 0.95, 1] {
            let (pose, bar) = try sample(Double(rep) + phase)
            #expect(pose.sides.allSatisfy { $0.hand != .handle })
            #expect(simd_distance(bar[3], rest[3]) < 0.0001)
            #expect(simd_distance(bar[1], rest[1]) < 0.0001)
            for end in [-shape.plateCenter, shape.plateCenter] {
                var lowest = Float.infinity
                for i in 0..<shape.facets {
                    let angle = (Float(i) + 0.5) * step
                    let point = SIMD4(shape.radius * sin(angle), end, shape.radius * cos(angle), 1)
                    lowest = min(lowest, (bar * point).y)
                }
                #expect(abs(lowest) < 0.0001)
            }
        }
    }
}

@Test func weightedRaisesStopAtShoulderHeightAndSquatsReachTheFloor() throws {
    let raise = try #require(ExerciseMotion.library["lateral-raise"])
    let pickup = try #require(ExerciseMotion.library["dumbbell-squat"])
    #expect(raise.prop == .pair)
    #expect(raise.barShape.halfHeight < pickup.barShape.halfHeight)
    for hand in raise.pose(at: raise.stops[2]).sides {
        #expect(abs(hand.fingers.y - hand.shoulder.y) < 0.01)
        #expect(abs(hand.fingers.x - hand.shoulder.x) > 0.50)
        #expect(hand.fingers.z > hand.shoulder.z + 0.18)
        let upper = simd_normalize(hand.elbow - hand.shoulder)
        let lower = simd_normalize(hand.wrist - hand.elbow)
        #expect((0.9...0.98).contains(simd_dot(upper, lower)))
    }
    for hand in pickup.pose(at: 0.5).sides {
        #expect(abs(Float(hand.fingers.y) - pickup.barShape.halfHeight) < 0.001)
    }
}

@Test func standingFlyBringsBothWeightsCloseWithoutCrossing() throws {
    let fly = try #require(ExerciseMotion.library["standing-chest-fly"])
    let shape = fly.barShape
    var closest = Float.infinity
    for tick in 0...240 {
        let bars = fly.barTransforms(for: fly.pose(at: Double(tick) / 240))
        try #require(bars.count == 2)
        // Project the full head of each dumbbell onto the line between the shoulders.
        var gap = bars[1][3].x - bars[0][3].x
        for bar in bars {
            let radial = SIMD2(bar[0].x, bar[2].x)
            gap -= (shape.halfGrip + shape.depth) * abs(bar[1].x) + shape.radius * simd_length(radial)
        }
        closest = min(closest, gap)
    }
    #expect(closest > 0 && closest < 0.06)
}

@Test func singleArmPressRaisesTheWeightAndKeepsTheFreeHandOnTheHip() throws {
    let press = try #require(ExerciseMotion.library["single-arm-shoulder-press"])
    for stop in press.stops {
        let pose = press.pose(at: stop)
        let bars = press.barTransforms(for: pose)
        try #require(bars.count == 1)
        #expect(simd_distance(pose.sides[0].fingers, pose.sides[0].hip) < 0.12)
        #expect(bars[0][3].y > Float(pose.chest.y))
    }
    let top = press.pose(at: press.stops[2])
    let weight = try #require(press.barTransforms(for: top).first)
    #expect(weight[3].y > Float(top.head.y) + 0.35)
}

@Test func dumbbellOnlyPressNeedsNoBench() throws {
    for name in ["dumbbell-chest-press", "chest-press"] {
        let press = try #require(ExerciseMotion.library[name])
        #expect(press.surface == .mat && press.prop == .pair)
        for arm in press.pose(at: press.stops[2]).sides {
            #expect(arm.elbow.y < 0.06)
            #expect(arm.wrist.y - arm.elbow.y > 0.275)
        }
    }
    let neutral = try #require(ExerciseMotion.library["dumbbell-chest-press"])
    let hands = AthleteRig.transforms(neutral.pose(at: 0.5))
    #expect(hands[13][1].x < -0.99 && hands[22][1].x > 0.99, "Palms face each other")
    let bench = try #require(ExerciseMotion.library["dumbbell-bench-press"])
    #expect(bench.surface == .bench && bench.prop == .pair)
}

@Test func reclinedLiftsKeepTheCorrectHandsLoaded() throws {
    for name in ["incline-bench-biceps-curl", "incline-bench-hammer-curl",
                 "incline-bench-triceps-extension", "single-arm-incline-bench-pullover"] {
        let lift = try #require(ExerciseMotion.library[name])
        #expect(lift.surface == .reclined && lift.prop == .single)
        #expect(!lift.alternating)
        for stop in lift.stops {
            let pose = lift.pose(at: stop)
            let weights = lift.barTransforms(for: pose)
            #expect(pose.sides[0].hand == .relaxed)
            #expect(weights.count == 1)
            let weight = try #require(weights.first)
            #expect(weight.columns.3 == SIMD4(SIMD3<Float>(pose.sides[1].fingers), 1))
        }
    }
    let press = try #require(ExerciseMotion.library["incline-dumbbell-bench-press"])
    #expect(press.alternating)
    let top = press.pose(at: 0)
    let low = press.pose(at: 0.5)
    #expect(press.barTransforms(for: low).count == 2)
    #expect(top.sides[0].fingers == low.sides[0].fingers)
    #expect(top.sides[1].fingers.y > low.sides[1].fingers.y + 0.35)
}

@Test func inclineRowAlternatesAgainstAStationaryPad() throws {
    let row = try #require(ExerciseMotion.library["dumbbell-row"])
    let bench = try #require(row.bench)
    #expect((30...45).contains(bench.back.slope * 180 / .pi))
    #expect(row.alternating && row.prop == .pair)
    let hang = row.pose(at: 0)
    for (mirror, active) in [(false, 1), (true, 0)] {
        let top = row.pose(at: row.stops[2], mirrored: mirror)
        let arm = top.sides[active]
        #expect(arm.fingers.y > hang.sides[active].fingers.y + 0.25)
        #expect(arm.elbow.z < arm.shoulder.z - 0.24)
        #expect(top.sides[1 - active].fingers == hang.sides[1 - active].fingers)
        #expect(top.chest == hang.chest)
        #expect(top.sides.map(\.toe) == hang.sides.map(\.toe))
    }
}

@Test func wallPressKeepsTheFeetAndPalmsFixed() throws {
    let press = try #require(ExerciseMotion.library["wall-push-up"])
    #expect(press.surface == .wall)
    let start = press.pose(at: 0)
    let low = press.pose(at: press.stops[2])
    #expect(low.chest.z - start.chest.z > 0.27)
    for stop in press.stops {
        for (arm, initial) in zip(press.pose(at: stop).sides, start.sides) {
            #expect(arm.wrist == initial.wrist)
            #expect(arm.toe == initial.toe)
            #expect(arm.elbow.y < arm.shoulder.y)
        }
    }
}

@Test func teachingPositions() throws {
    let press = try #require(ExerciseMotion.library["push-up"])
    let topArm = press.pose(at: 0).sides[0]
    #expect(simd_distance(topArm.shoulder, topArm.wrist) > 0.575)
    #expect(press.pose(at: 0).chest.y - press.pose(at: press.stops[2]).chest.y > 0.3)
    let lunge = try #require(ExerciseMotion.library["reverse-lunge"])
    let low = lunge.pose(at: lunge.stops[2])
    #expect(low.sides[0].ankle == lunge.pose(at: 0).sides[0].ankle)
    #expect(low.sides[1].ankle.z < -0.75)
    #expect(low.sides[1].knee.y < 0.21)
    #expect(lunge.pose(at: lunge.stops[2], mirrored: true).sides[0].ankle.z < -0.75)
    let chop = try #require(ExerciseMotion.library["wood-chop"])
    let bottom = try #require(chop.pose(at: chop.stops[1]).weight)
    let top = try #require(chop.pose(at: chop.stops[3]).weight)
    #expect(top.x > 0 && bottom.x < 0 && top.y - bottom.y > 0.85)
}

@Test func singleLegTeachingPositions() throws {
    let clips = ExerciseMotion.library
    for key in ["single-leg-deadlift", "single-leg-hinge"] {
        let clip = try #require(clips[key])
        for mirror in [false, true] {
            let lead = mirror ? 1 : 0
            let peak = clip.pose(at: 0.5, mirrored: mirror)
            let rear = peak.sides[1 - lead]
            #expect(peak.sides[lead].ankle == clip.pose(at: 0).sides[lead].ankle)
            #expect(rear.ankle.z < peak.pelvis.z - 0.7)
            #expect(simd_distance(rear.hip, rear.ankle) > 0.84)
            #expect(simd_dot(simd_normalize(rear.ankle - rear.hip), simd_normalize(peak.chest - peak.pelvis)) < -0.97)
        }
    }
    let curtsy = try #require(clips["curtsy-lunge"]).pose(at: 0.5)
    #expect(curtsy.sides[1].ankle.x < curtsy.sides[0].ankle.x - 0.15)
    #expect(abs(curtsy.sides[0].knee.x - curtsy.sides[0].ankle.x) < 0.04)
    for key in ["lateral-lunge", "side-lunge"] {
        let clip = try #require(clips[key])
        let wide = clip.pose(at: 0.5)
        #expect(wide.sides[1].ankle.x > clip.pose(at: 0).sides[1].ankle.x + 0.55)
        #expect(abs(wide.sides[1].knee.x - wide.sides[1].ankle.x) < 0.05)
        #expect(simd_distance(wide.sides[0].hip, wide.sides[0].ankle) > 0.84)
    }
    let crunch = try #require(clips["standing-elbow-to-knee"]).pose(at: 0.5)
    #expect((0.09...0.16).contains(simd_distance(crunch.sides[0].elbow, crunch.sides[1].knee)))
    // The rear foot can bend onto the ball in a lunge. Its toe should
    // follow the heel once the entire foot is clear of the floor.
    let floor = AthleteRig.transforms(try #require(clips["reverse-lunge"]).pose(at: 0.5))
    let lifted = AthleteRig.transforms(try #require(clips["single-leg-deadlift"]).pose(at: 0.5))
    #expect(floor[17].columns.1.y > 0.99 && floor[16].columns.1.y < 0.55)
    #expect(simd_dot(lifted[16].columns.1, lifted[17].columns.1) > 0.99)
}

@Test func rearForefootStaysFlatThroughLungeContact() throws {
    let lunge = try #require(ExerciseMotion.library["reverse-lunge"])
    // The last two millimetres of approach must not roll the shoe onto its tip.
    let contact = (0...480).map { lunge.pose(at: Double($0) / 480) }.filter {
        $0.sides[1].ankle.y > 0.14 && $0.sides[1].toe.y <= 0.038
    }
    let peak = try #require(contact.map { abs(AthleteRig.transforms($0)[17].columns.1.z) }.max())
    #expect(peak < 0.005)
}

@Test func forefootUnrollsSmoothlyAsTheKneeDrivesUnderTheTorso() throws {
    let kick = try #require(ExerciseMotion.library["bear-hover-donkey-kick"])
    let frames = Int(ceil(kick.duration * 60))
    let toes = (0...frames).map {
        simd_quatf(AthleteRig.transforms(kick.pose(at: Double($0) / Double(frames)))[17])
    }
    let peak = try #require(zip(toes, toes.dropFirst()).map {
        2 * acos(min(1, abs(simd_dot($0, $1))))
    }.max())
    #expect(peak < Float.pi / 18)
}

@Test func quadrupedSupportAndClimberClearance() throws {
    let bird = try #require(ExerciseMotion.library["bird-dog"])
    let climber = try #require(ExerciseMotion.library["mountain-climber"])
    for mirror in [false, true] {
        let start = bird.pose(at: 0, mirrored: mirror)
        let hand = mirror ? 0 : 1
        let knee = 1 - hand
        var reach = 1.0
        var clearance = 1.0
        for i in 0...240 {
            let t = Double(i) / 240
            let pose = bird.pose(at: t, mirrored: mirror)
            let support = pose.sides[hand]
            #expect(support.wrist == start.sides[hand].wrist)
            #expect(pose.sides[knee].knee == start.sides[knee].knee)
            #expect(abs(pose.sides[0].hip.y - pose.sides[1].hip.y) < 0.001)
            reach = min(reach, simd_distance(support.shoulder, support.wrist))
            clearance = min(clearance, climber.pose(at: t, mirrored: mirror).sides[hand].knee.y)
        }
        #expect(reach > 0.57)
        #expect(clearance > 0.065)
        let high = bird.pose(at: bird.stops[2], mirrored: mirror)
        #expect(high.sides[knee].wrist.z > high.chest.z + 0.54)
        #expect(high.sides[hand].ankle.z < high.pelvis.z - 0.83)
    }
}

// Card review targets for the rig. Foreshortening means 2D knee angles and
// shoulder separation cannot be used as literal 3D joint measurements.
@Test func cardStanceDepthAndTurn() throws {
    for motion in measured.values {
        let poses = motion.stops.map { motion.pose(at: $0) }
        let start = try #require(poses.first)
        let a = start.sides[0], b = start.sides[1]
        let stance = simd_distance(a.ankle, b.ankle) / simd_distance(a.shoulder, b.shoulder)
        let angles = poses.flatMap(\.sides).map { limb in
            let thigh = simd_normalize(limb.hip - limb.knee)
            let shin = simd_normalize(limb.ankle - limb.knee)
            return atan2(simd_length(simd_cross(thigh, shin)), simd_dot(thigh, shin)) * 180 / Double.pi
        }
        let deepest = try #require(angles.min())
        let yaw = poses.map { pose in
            let across = pose.sides[1].shoulder - pose.sides[0].shoulder
            return atan2(-across.z, across.x) * 180 / Double.pi
        }
        let width: ClosedRange<Double>
        let knee: ClosedRange<Double>
        switch motion.id {
        case "push-up":
            width = 0.4...0.7
            knee = 175...180
            #expect(poses[2].chest.y - 0.112 > 0.04)
            #expect(poses[2].pelvis.y - 0.112 > 0.04)
        case "wood-chop":
            width = 1.4...1.8
            knee = 80...120
            #expect(yaw[1] < -30 && yaw[3] > 45)
            #expect(poses[3].sides[0].ankle.y > a.ankle.y + 0.05)
        case "bent-over-row":
            width = 0.8...1.2
            knee = 110...155
        case "reverse-lunge":
            width = 0.5...0.9
            knee = 70...100
        case "bodyweight-squat", "squat":
            width = 0.9...1.3
            knee = 65...100
        default: Issue.record("Unexpected authored motion in card pack"); return
        }
        #expect(width.contains(stance))
        #expect(knee.contains(deepest))
        if motion.id != "wood-chop" {
            #expect(yaw.allSatisfy { abs($0) < 5 })
        }
    }
}

@Test func skinTransformsAndHipDrive() throws {
    for motion in ExerciseMotion.library.values {
        for mirror in [false, true] {
            var previous = [simd_float4x4]()
            var maxSwing: Float = 0
            for frame in 0...120 {
                let pose = motion.pose(at: Double(frame) / 120, mirrored: mirror)
                let bones = AthleteRig.transforms(pose)
                for (a,b) in zip(previous,bones) {
                    let cosine = abs(simd_dot(simd_quatf(a).vector, simd_quatf(b).vector))
                    maxSwing = max(maxSwing, 2 * acos(min(1,cosine)))
                }
                previous = bones
                #expect(bones.count == AthleteRig.bind.count)
                #expect(bones.allSatisfy { abs(simd_determinant($0) - 1) < 0.0001 })
            }
            #expect(maxSwing < 0.4, "\(motion.id) swings \(maxSwing)")
            let next = motion.pose(at: 0, mirrored: mirror != motion.alternating)
            let seam = zip(previous, AthleteRig.transforms(next)).map { a, b in
                abs(simd_dot(simd_quatf(a).vector, simd_quatf(b).vector))
            }
            #expect(seam.allSatisfy { $0 > 0.999996 }, "\(motion.id) changes direction across repeats")
        }
    }
    let chop = try #require(ExerciseMotion.library["wood-chop"])
    func hipYaw(_ t: Double) -> Double {
        let sides = chop.pose(at: t).sides
        let axis = sides[1].hip - sides[0].hip
        return atan2(-axis.z, axis.x)
    }
    #expect((30...45).contains((hipYaw(0.68) - hipYaw(0.24)) * 180 / .pi))
}

#if os(macOS)
import Foundation

private enum HandContact {
    case planted, diamond, fist
}

// Use the contact patches of the skin, independent of which joint moves
// each pad. A shared curl leaves the little finger pointing below a fist.
private func checkHandContacts(_ bind: [SIMD3<Float>], _ posed: [SIMD3<Float>], contact: HandContact = .planted,
                               height: Float = 0, signs: [Float] = [-1, 1]) {
    for sign in signs {
        let hand = bind.indices.filter { sign * bind[$0].x > 0.765 }
        let palm = hand.filter { i in
            (0.799...0.843).contains(sign * bind[i].x) && bind[i].y < 1.432 && bind[i].z < 0.037
        }
        let thumb = hand.filter { sign * bind[$0].x < 0.85 && bind[$0].z > 0.046 }
        let fingers = [Float(0.034), 0.011, -0.011, -0.034].map { center in
            hand.filter { sign * bind[$0].x > 0.875 && abs(bind[$0].z - center) < 0.011 }
        }
        switch contact {
        case .fist:
            let tips = fingers.map { finger in finger.filter { sign * bind[$0].x > 0.897 } }
            func touches(_ pad: [Int], _ area: [Int]) -> Bool {
                pad.contains { i in area.contains { simd_distance(posed[i], posed[$0]) < 0.004 } }
            }
            for pad in tips { #expect(touches(pad, palm), "Fingertips curl into the palm") }
            for pad in tips.prefix(2) { #expect(touches(pad, thumb), "Thumb rests across the first two fingers") }
        case .planted, .diamond:
            let heel = hand.filter { sign * bind[$0].x < 0.799 }
            for patch in [heel, palm, thumb] + fingers {
                #expect(patch.contains { abs(posed[$0].y - height) < 0.002 }, "Plant the heel, palm and all five digits")
            }
            if contact == .diamond {
                for patch in [thumb, fingers[0]] {
                    let gap = patch.map { sign * posed[$0].x }.min()
                    #expect(gap.map { (0...0.001).contains($0) } == true, "Meet at the midline without crossing")
                }
            }
        }
    }
}

// Check the actual deformed surface. Passing the joint tests alone once
// left the fingertips below the mat by four millimetres.
private func inFlight(_ name: String, stop: Int) -> Bool {
    switch name {
    case "jump", "squat-jump", "jumping-squat", "butt-kick", "running-in-place", "run", "running",
         "sprint", "spot-sprint", "sprint-in-place", "high-knee-run", "running-in-place-high-knees",
         "lunge-jump", "jumping-lunge", "switch-lunge", "split-jump", "scissor-jump",
         "small-scissor-switch", "scissor-jack", "scissor-lunge", "split-jumps",
         "alternating-lunge-jump", "speed-skater", "skater-jump", "skater-hop", "skater-lunge",
         "jump-rope", "single-bounce", "ghost-rope", "rope-jump", "run-in-place",
         "side-to-side-hop", "ski-jump", "ski-hop", "star-jump", "star-jack",
         "running-and-punching", "high-knees-with-punches", "box-toe-tap":
        return stop == 2
    case "box-jump", "low-box-jump": return stop == 1
    case "tuck", "squat-and-jump-squat", "squat-jack-heel-click", "lateral-lunge-hop", "lateral-lunge-jump", "stutter-lunge-drive":
        return stop == 3
    case "adductor-squat-jump", "in-out-squat-jump", "low-squat-jack", "jack-in-the-box-squat",
         "tuck-jump", "pop-squat", "squat-jack", "jump-into-squat",
         "power-jack", "seal-jack", "fly-jack", "drop-squat", "squat-twist",
         "press-jack", "jumping-jack-to-overhead-press", "overhead-press-squat-jack",
         "slam-squat-jack", "dumbbell-slam-jack",
         "hop-to-split-jump", "scissor-jump-to-squat-jump",
         "battle-rope-jumping-jack", "battle-rope-double-slam-with-jumping-jacks":
        return stop == 1 || stop == 3
    default: return false
    }
}

private func checkBoardContact(_ motion: ExerciseMotion, _ bind: [SIMD3<Float>],
                               _ deformed: [SIMD3<Float>]) throws {
    let board = try #require(motion.bench)
    let bar = try #require(board.bar)
    let pad = board.back
    let local = simd_float3x3(pad.rotation).transpose
    let half = pad.size / 2
    let flat = half - ExerciseMotion.BenchPad.cornerRadius
    let supported = bind.indices.contains { i in
        let p = local * (deformed[i] - pad.center)
        return (0.76...1.5).contains(bind[i].y) && abs(bind[i].x) < 0.18
            && abs(p.x) < flat.x && abs(p.z) < flat.z && abs(p.y - half.y) < 0.002
    }
    #expect(supported, "\(motion.id) needs back or hip support")
    let feet = motion.surface == .feetUpBoard
    for sign: Float in [-1, 1] {
        let contact = bind.indices.filter { i in
            feet ? bind[i].y < 0.112 && sign * bind[i].x > 0 : sign * bind[i].x > 0.765
        }
        let gap = try #require(contact.map { i in
            let p = deformed[i] - bar.center
            return feet ? bar.rollerGap(deformed[i]) : simd_length(SIMD2(p.y, p.z)) - bar.gripRadius
        }.min())
        #expect((0...0.002).contains(gap), "\(motion.id) needs both contacts on the bar")
    }
}

private func checkDumbbellTap(_ bind: [SIMD3<Float>], _ posed: [SIMD3<Float>], weight: SIMD3<Float>,
                              shape: ExerciseMotion.BarShape, hand: Bool) throws {
    // Only the horizontal face of the near hex plate should receive the tap.
    let gap = bind.indices.compactMap { i -> Float? in
        guard hand ? bind[i].x > 0.765 : bind[i].y < 0.112 else { return nil }
        let offset = posed[i] - weight
        guard abs(offset.x - shape.plateCenter) <= shape.depth / 2,
              abs(offset.z) <= shape.radius / 2 else { return nil }
        return offset.y - shape.halfHeight
    }.min()
    let contact = try #require(gap)
    #expect((0...0.002).contains(contact), "Dumbbell tap clearance \(contact) at \(hand ? "hand" : "shoe")")
}


@Test(arguments: ["Athlete", "AthleteFemale"])
func motionMeshContacts(resource: String) throws {
    let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    let url = directory.appending(path: "../../../WorkoutBuddy/Resources/\(resource).bin")
    let raw = try AthleteMesh(data: Data(contentsOf: url))
    let vertices = raw.vertices.withUnsafeBytes { buffer in
        stride(from: 0, to: buffer.count, by: 12).map { i in
            SIMD3<Float>(buffer.load(fromByteOffset: i, as: Float.self),
                         buffer.load(fromByteOffset: i+4, as: Float.self),
                         buffer.load(fromByteOffset: i+8, as: Float.self))
        }
    }
    let mesh = (vertices: vertices,
                indices: raw.indices.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map(Int.init) },
                bones: raw.bones.withUnsafeBytes { $0.bindMemory(to: SIMD4<UInt16>.self).map { SIMD4<Int>(truncatingIfNeeded: $0) } },
                weights: raw.weights.withUnsafeBytes { Array($0.bindMemory(to: SIMD4<Float>.self)) })
    try #require(mesh.vertices.count == mesh.bones.count && mesh.weights.count == mesh.vertices.count)
    let rear = mesh.vertices.indices.filter { index in
        let point = mesh.vertices[index]
        return (0.77...0.91).contains(point.y) && point.z < -0.05
    }
    // Compare the same patch of skin on two knees and during single-knee support.
    let kneeChecks: [String: (rest: Double, transfer: Double)] = [
        "kneeling-squat": (0, 0.125), "kneel-to-squat": (0, 0.125), "kneel-to-squat-pulse": (0, 0.125),
        "surrender": (0.5, 0.375), "kettlebell-surrender": (0.5, 0.375), "dumbbell-surrender": (0.5, 0.375),
        "prisoner-squat-to-overhead-press": (0.5, 0.375)
    ]
    var kneeTravel = [String: [Float]]()
    for (name, motion) in ExerciseMotion.library {
        var restingShoulders = [SIMD3<Float>]()
        var restingArms = [Float]()
        var restingUpperBack: Float?
        // The transfer from shoulder to elbow falls between the teaching poses.
        let getUp = ["half-turkish-get-up", "turkish-get-up", "kettlebell-get-up"].contains(name)
        let transfer = name == "turkish-sit-up" ? 1.0 / 12 : 0.32 / motion.duration
        let roll = getUp || name == "turkish-sit-up" ? [transfer, 1 - transfer] : []
        let pivot = getUp ? [4.65, 5.6].map { $0 / motion.duration } : []
        let kneeling = kneeChecks[name]
        var plantedKnee = [Int: SIMD3<Float>]()
        let stops = motion.stops + roll + pivot + (kneeling.map { [$0.transfer] } ?? [])
        for (index, stop) in stops.enumerated() {
            let pose = motion.pose(at: stop)
            let bones = AthleteRig.transforms(pose)
            var deformed = mesh.vertices
            var low = [Float](repeating: .infinity, count: bones.count)
            var high = [Float](repeating: -.infinity, count: bones.count)
            for i in mesh.vertices.indices {
                let weights = mesh.weights[i], indices = mesh.bones[i]
                var position = SIMD4<Float>.zero
                var dominant = 0
                for j in 0..<4 {
                    if weights[j] > weights[dominant] { dominant = j }
                    let k = indices[j]
                    let offset = SIMD4(mesh.vertices[i] - AthleteRig.bind[k], 1)
                    position += weights[j] * (bones[k] * offset)
                }
                // The rear panel shares the pelvis pivot and bears the seat contact.
                let joint = indices[dominant] == 66 ? 0 : indices[dominant]
                low[joint] = min(low[joint], position.y)
                high[joint] = max(high[joint], position.y)
                deformed[i] = SIMD3(position.x,position.y,position.z)
            }
            var stretch: Float = 0
            for index in mesh.indices.indices {
                let a = mesh.indices[index]
                let b = mesh.indices[index % 3 == 2 ? index - 2 : index + 1]
                let length = simd_distance(mesh.vertices[a],mesh.vertices[b])
                stretch = max(stretch, simd_distance(deformed[a],deformed[b]) / length)
            }
            #expect(stretch < 10, "\(name) at \(stop) stretches \(stretch)x")
            #expect(low.allSatisfy { $0 >= -0.002 }, "\(name) at \(stop): \(low)")
            if stop == kneeling?.rest {
                for i in vertices.indices where vertices[i].x > 0 && (0.40...0.55).contains(vertices[i].y)
                    && deformed[i].y <= 0.002 {
                    plantedKnee[i] = deformed[i]
                }
            }
            if stop == kneeling?.transfer {
                kneeTravel[name] = plantedKnee.compactMap { i, start -> Float? in
                    let p = deformed[i]
                    guard p.y <= 0.002 else { return nil }
                    return simd_length(SIMD2(p.x - start.x, p.z - start.z))
                }
            }
            // A centred hand landmark can still leave the bar through the palm.
            for limb in pose.sides where limb.hand.holdsHandle {
                let axis = simd_normalize(SIMD3<Float>(try #require(limb.gripAxis)))
                var gap = Float.infinity
                for point in deformed {
                    let delta = point - SIMD3<Float>(limb.fingers)
                    let along = simd_dot(delta, axis)
                    if abs(along) < 0.04 { gap = min(gap, simd_length(delta - along * axis)) }
                }
                let upper: Float = limb.hand == .barbell ? 0.0155 : 0.019
                #expect((0.014...upper).contains(gap), "\(name) at \(stop) grip radius \(gap)")
            }
            // Check the bends too. A hand can wrap the middle of the bar
            // correctly while the little finger crosses the adjacent horn.
            for transform in motion.kettlebells(for: pose) {
                let path = motion.bellShape.handle.map { point in
                    let p = transform * SIMD4(point, 1)
                    return SIMD3(p.x, p.y, p.z)
                }
                var clearance = Float.infinity
                for (a, b) in zip(path, path.dropFirst()) {
                    let axis = b - a
                    let lengthSquared = simd_length_squared(axis)
                    for point in deformed {
                        let t = simd_dot(point - a, axis) / lengthSquared
                        let closest = a + max(0, min(1, t)) * axis
                        clearance = min(clearance, simd_distance(point, closest))
                    }
                }
                #expect(abs(clearance - ExerciseMotion.Kettlebell.handleRadius) < 0.002,
                        "\(name) at \(stop) handle clearance \(clearance)")
                guard motion.prop == .rack else { continue }
                let inverse = transform.inverse
                let shape = motion.bellShape
                let local = deformed.map { point in
                    let p = inverse * SIMD4(point, 1)
                    return (SIMD3(p.x, p.y, p.z) - shape.center) / shape.radii
                }
                let outside = local.map(simd_length).min() ?? 0
                #expect(outside >= 0.99, "\(name) at \(stop) intersects bell at radius \(outside)")

                // The bell rests between two rings of forearm vertices. Test
                // the faces between them in the bell's unit-sphere space.
                var nearest = Float.infinity
                for j in stride(from: 0, to: mesh.indices.count, by: 3) {
                    let a = mesh.indices[j]
                    guard (0.60...0.765).contains(abs(mesh.vertices[a].x)) else { continue }
                    let center = (local[a] + local[mesh.indices[j+1]] + local[mesh.indices[j+2]]) / 3
                    nearest = min(nearest, simd_length(center))
                }
                #expect((0.99...1.035).contains(nearest), "\(name) at \(stop) forearm clearance \(nearest)")
            }
            if name == "alternating-hands-and-feet-tap", index == 1 || index == 3 {
                try checkDumbbellTap(mesh.vertices, deformed, weight: SIMD3<Float>(try #require(pose.weight)),
                                     shape: motion.barShape, hand: index == 1)
            }
            if motion.prop.restsOnHips {
                let weight = SIMD3<Float>(try #require(pose.weight))
                let end = motion.barShape.halfGrip + motion.barShape.depth + 0.005
                for sign: Float in [-1, 1] {
                    let steady = mesh.vertices.indices.contains { i in
                        let delta = deformed[i] - weight
                        return mesh.vertices[i].x * sign > 0.765 && (0...0.002).contains(sign * delta.x - end)
                            && simd_length(SIMD2(delta.y, delta.z)) <= 0.022
                    }
                    #expect(steady, "\(name) at \(stop) hand off the end cap")
                }
            }
            if motion.surface == .rower {
                let seat = deformed.filter { abs($0.z - Float(pose.pelvis.z)) < 0.10 }.map(\.y).min()
                let contact = try #require(seat)
                #expect(abs(contact - ExerciseMotion.Rower.seatHeight) < 0.002)
            } else if motion.surface.usesPedals {
                let saddle = deformed.map { ($0 - ExerciseMotion.Bike.saddle) / ExerciseMotion.Bike.padding }
                let contact = try #require(saddle.map(simd_length).min())
                if name == "air-bike-stand-up-sit-down" && index >= 2 {
                    #expect(contact > 2, "\(name) must clear the saddle")
                } else {
                    #expect((1...1.05).contains(contact), "\(name) saddle contact")
                }
            } else if motion.surface.usesBoard {
                #expect(low.min() ?? 0 > 0, "\(name) should clear the floor")
                try checkBoardContact(motion, mesh.vertices, deformed)
            } else if motion.surface == .sealBench || motion.surface == .declineBench {
                let pad = try #require(motion.bench?.back)
                let local = simd_float3x3(pad.rotation).transpose
                let half = pad.size / 2
                let flat = half - ExerciseMotion.BenchPad.cornerRadius
                let contact = deformed.map { local * ($0 - pad.center) }.filter {
                    abs($0.x) < flat.x && abs($0.z) < flat.z && abs($0.y - half.y) < 0.002
                }
                #expect(low.min() ?? 0 > 0, "\(name) should clear the floor")
                #expect(contact.contains { $0.z < -0.15 }, "\(name) needs thigh support")
                for sign: Float in [-1, 1] {
                    #expect(contact.contains { $0.z > 0.4 && sign * $0.x > 0.02 }, "\(name) lifts the chest")
                }
            } else if let size = motion.surface.platformSize {
                let clearance: Float
                if motion.surface == .crossBench {
                    clearance = deformed.lazy.map(ExerciseMotion.Bench.flat.crossClearance).min() ?? .infinity
                } else {
                    let deck = deformed.lazy.filter { abs($0.x) < size.x / 2 && abs($0.z) < size.z / 2 }
                    clearance = deck.map(\.y).min().map { $0 - size.y } ?? .infinity
                }
                let floor = try #require(low.min())
                #expect(clearance >= -0.001, "\(name) crosses the platform")
                let lowering = name == "step-down" || name == "box-step-down"
                if motion.surface == .chair || motion.surface == .tallBox {
                    let seatedLegWork = name == "leg-extension" || name == "seated-march"
                    let remainsSeated = seatedLegWork || ["seated-shoulder-press", "dumbbell-triceps-extension",
                                                          "seated-hip-abduction", "pull-apart"].contains(name)
                    let seatedStop = motion.surface == .chair ? 0 : 2
                    #expect(floor < 0.002, "\(name) needs a planted foot")
                    if remainsSeated || index == seatedStop {
                        #expect(clearance < 0.002, "\(name) must meet the seat")
                        if seatedLegWork {
                            for side: Float in [-1, 1] {
                                #expect(deformed.contains {
                                    (0.02...size.x / 2).contains(side * $0.x) && abs($0.z) < size.z / 2
                                        && abs($0.y - size.y) < 0.002
                                }, "\(name) must keep both hips supported")
                            }
                        }
                    } else if index == 0 || index == 2 {
                        #expect(clearance > 0.20, "\(name) must stand up")
                    }
                } else if inFlight(name, stop: index) {
                    #expect(min(floor, clearance) > 0.01, "\(name) must leave both surfaces")
                } else if name == "dip" || name == "triceps-dip" {
                    #expect(floor < 0.002, "The heels stay on the floor")
                    for sign: Float in [-1, 1] {
                        let hand = mesh.vertices.indices.filter { sign * mesh.vertices[$0].x > 0.765 }
                        let base = hand.filter { sign * mesh.vertices[$0].x < 0.843 }
                        #expect(base.contains { abs(deformed[$0].y - size.y) < 0.002 })
                        for center in [Float(0.034), 0.011, -0.011, -0.034] {
                            let tips = hand.filter { abs(mesh.vertices[$0].z - center) < 0.011 }
                            #expect(tips.contains {
                                let front = deformed[$0].z - size.z / 2
                                return (0...0.009).contains(front) && deformed[$0].y < size.y - 0.012
                            }, "Wrap each fingertip over the pad")
                        }
                    }
                } else if name.hasSuffix("push-up") || name == "elevated-plank" {
                    #expect(floor < 0.002 && clearance < 0.002, "Keep contact on both levels")
                    let height = name.contains("decline") ? Float(0) : size.y
                    let signs: [Float] = pose.sides.indices.filter {
                        abs(pose.sides[$0].wrist.y - Double(height) - 0.047) < 0.001
                    }.map { $0 == 0 ? -1 : 1 }
                    #expect(!signs.isEmpty, "Keep a palm on the support")
                    checkHandContacts(mesh.vertices, deformed, height: height, signs: signs)
                } else if motion.surface == .crossBench {
                    #expect(floor < 0.002, "\(name) needs a planted foot")
                    for sign: Float in [-1, 1] {
                        let supported = mesh.vertices.indices.contains { i in
                            let p = mesh.vertices[i]
                            return sign * p.x > 0.02 && (1.20...1.5).contains(p.y) && p.z < -0.045
                                && abs(ExerciseMotion.Bench.flat.crossClearance(deformed[i])) < 0.002
                        }
                        #expect(supported, "\(name) needs both shoulder blades on the pad")
                    }
                } else if name == "box-toe-tap" {
                    #expect(floor < 0.002)
                    if index == 0 { #expect(abs(clearance) < 0.002, "Touch the box without standing on it") }
                } else if lowering || index == 2 {
                    #expect(clearance < 0.002, "\(name) misses the tread")
                } else {
                    #expect(min(floor, clearance) < 0.002, "\(name) has no support")
                }
                if lowering && index == 2 {
                    #expect(floor < 0.001, "\(name) misses the heel tap")
                    #expect(pose.sides[1].toe.y > 0.048, "\(name) must tap heel first")
                }
                if name == "box-step-down" {
                    let bells = motion.kettlebells(for: pose)
                    #expect(bells.count == 2)
                    for bell in bells {
                        #expect(abs(bell.columns.0.z) > 0.99, "Hang the handle along the thigh")
                    }
                }
            } else if motion.surface == .pullUpBar {
                typealias Bar = ExerciseMotion.PullUpBar
                #expect(low.min() ?? 0 > 0.05, "\(name) needs room below both feet")
                #expect(motion.demoEquipment == ["Pull-up Bar"])
                for side in pose.sides {
                    let offset = SIMD3<Float>(side.fingers) - Bar.center
                    #expect(simd_length(SIMD2(offset.y, offset.z)) < 0.001 && abs(offset.x) < Bar.halfSpan)
                    #expect(side.hand.holdsHandle)
                }
                if name == "pull-up" && index == 2 {
                    let chin = bones[4] * SIMD4<Float>(0, -0.090, 0.046, 1)
                    #expect(chin.y - 0.020 > Bar.center.y + Bar.radius)
                }
            } else if inFlight(name, stop: index) {
                #expect(low.min() ?? 0 > 0.025, "\(name) should clear the floor")
                if name == "squat-jack-heel-click" {
                    // The inner edges of the heels meet while the forefeet stay apart.
                    for sign: Float in [-1, 1] {
                        let sole = mesh.vertices.indices.filter { sign * mesh.vertices[$0].x > 0 && mesh.vertices[$0].y < 0.06 }
                        let heel = sole.filter { mesh.vertices[$0].z < 0 }
                        let toe = sole.filter { mesh.vertices[$0].z > 0.14 }
                        let inside = try #require(heel.map { sign * deformed[$0].x }.min())
                        #expect(inside >= 0 && inside < 0.001)
                        #expect(toe.allSatisfy { sign * deformed[$0].x > 0.01 })
                    }
                }
            } else if !cardio.contains(name) && name != "burpee" {
                #expect(low.min() ?? 1 < 0.003, "\(name) floating")
            }
            if motion.prop.usesBall {
                let center = SIMD3<Float>(try #require(pose.weight))
                let gap = deformed.map { simd_distance($0, center) - ExerciseMotion.medicineBallRadius }
                #expect(gap.min() ?? -1 > -0.0002, "\(name) intersects ball")
                if motion.prop == .rollingBall {
                    #expect(abs(center.y - ExerciseMotion.medicineBallRadius) < 0.00001)
                    checkHandContacts(mesh.vertices, deformed, signs: [-1])
                    if index > 0 {
                        checkHandContacts(mesh.vertices, gap.map { [0, $0, 0] }, signs: [1])
                    }
                } else if motion.prop == .medicineBall || index == 0 || index == 3 {
                    checkHandContacts(mesh.vertices, gap.map { [0, $0, 0] })
                }
                if motion.prop == .freeMedicineBall {
                    let target = try #require(motion.wallTarget)
                    #expect(abs(target.z + ExerciseMotion.medicineBallRadius - ExerciseMotion.wallZ) < 0.0001)
                    #expect(target.y + ExerciseMotion.targetRadius < motion.wallSize.y)
                }
            }
            switch name {
            case "plank-toe-tap", "pike-shoulder-tap":
                guard index == 2 else { break }
                let shoulder = name == "pike-shoulder-tap"
                let tips = mesh.vertices.indices.filter { mesh.vertices[$0].x > 0.908 }
                let target = mesh.vertices.indices.filter { i in
                    let p = mesh.vertices[i]
                    if shoulder { return (-0.26 ... -0.08).contains(p.x) && (1.23...1.51).contains(p.y) }
                    return p.x < 0 && p.y < 0.20 && p.z > 0.09
                }
                // The sleeve triangles are coarser than those on the toe box.
                let tolerance: Float = shoulder ? 0.010 : 0.004
                let touches = tips.contains { i in
                    target.contains { simd_distance(deformed[i], deformed[$0]) < tolerance }
                }
                #expect(touches, "\(name) reach the opposite side with the fingertips")
            case "wall-angel", "wall-slide":
                let panel = motion.wallSize
                #expect(deformed.allSatisfy { $0.z <= ExerciseMotion.wallZ && $0.y < panel.y })
                for sign: Float in [-1, 1] {
                    for span: ClosedRange<Float> in [0.50...0.71, 0.75...0.95] {
                        let touches = mesh.vertices.indices.contains { i in
                            span.contains(sign * mesh.vertices[i].x) && abs(deformed[i].x) < panel.x / 2 &&
                                ExerciseMotion.wallZ - deformed[i].z < 0.002
                        }
                        #expect(touches, "\(name) forearms and hands should stay on the wall")
                    }
                }
            case "step-jack", "step-jack-to-front-arms", "toe-tap":
                if stop == 0.5 {
                    #expect(low[17] >= 0 && low[17] < 0.002, "\(name) taps with the inside of the toe")
                    #expect(low[16] > 0.015, "\(name) keeps the tapping heel up")
                }
            case "wall-sit", "wall-sit-with-leg-extension", "wall-sit-with-leg-lift",
                 "wall-sit-and-calf-raise-alternating-leg-extension":
                #expect(deformed.allSatisfy { $0.z <= ExerciseMotion.wallZ })
                for height in [pose.pelvis.y, pose.chest.y] {
                    let touches = deformed.contains {
                        abs($0.y - Float(height)) < 0.12 && ExerciseMotion.wallZ - $0.z < 0.002
                    }
                    #expect(touches, "\(name) needs support at the hips and upper back")
                }
                for (side, foot) in zip(pose.sides, [8, 17]) where side.toe.y < 0.037 {
                    #expect(low[foot] < 0.003, "\(name) lifts the supporting foot")
                }
            case "wall-push-up", "leg-swing":
                // Turn the panel into the support plane used by the floor test.
                let points = deformed.map { SIMD3($0.x, ExerciseMotion.wallZ - $0.z, $0.y) }
                #expect(points.allSatisfy { $0.y >= 0 })
                let swing = name == "leg-swing"
                checkHandContacts(mesh.vertices, points, signs: swing ? [-1] : [-1, 1])
                #expect(max(low[7], low[8]) < 0.003)
                if swing {
                    #expect(min(low[16], low[17]) > 0.01)
                } else {
                    #expect(max(low[16], low[17]) < 0.003)
                }
            case "diagonal-getup":
                checkHandContacts(mesh.vertices, deformed, signs: [-1])
                if stop == motion.stops[2] {
                    let elbow = SIMD3<Float>(pose.sides[0].elbow)
                    #expect(deformed.contains { $0.y < 0.002 && simd_distance($0, elbow) < 0.09 })
                }
            case "turkish-sit-up", "half-turkish-get-up", "turkish-get-up", "kettlebell-get-up":
                if getUp {
                    let bells = motion.kettlebells(for: pose)
                    #expect(bells.count == 1)
                    let center = try #require(bells.first) * SIMD4(motion.bellShape.center, 1)
                    let offset = SIMD3(center.x, center.y, center.z) - SIMD3<Float>(pose.sides[1].shoulder)
                    #expect(offset.y > 0.54 && simd_length(SIMD2(offset.x, offset.z)) < 0.01)
                    if pivot.contains(stop) {
                        let knee = SIMD3<Float>(pose.sides[0].knee)
                        #expect(deformed.contains { $0.y < 0.002 && simd_distance($0, knee) < 0.09 })
                    }
                }
                if !getUp || index < 2 || roll.contains(stop) || stop == pivot.first {
                    checkHandContacts(mesh.vertices, deformed, signs: [-1])
                }
                guard roll.contains(stop) else { break }
                let back = vertices.indices.filter { i in
                    let p = vertices[i]
                    return (1.21...1.50).contains(p.y) && abs(p.x) < 0.158 && p.z < -0.015
                }
                let clearance = try #require(back.map { deformed[$0].y }.min())
                #expect(clearance < 0.002, "Keep the upper back supported through the roll at \(stop)")
            case "punch":
                checkHandContacts(mesh.vertices, deformed, contact: .fist)
            case "t-push-up", "push-up-t-rotation", "push-up-with-rotation", "push-up-to-side-plank",
                 "side-plank-to-wide-arm-push-up", "opening-plank", "plank-open-up":
                checkHandContacts(mesh.vertices, deformed, signs: [-1])
                #expect(max(min(low[7], low[8]), min(low[16], low[17])) < 0.002,
                        "\(name) needs both shoes grounded through the turn")
            case "diamond-push-up", "diamond-push-up-mountain-climber":
                checkHandContacts(mesh.vertices, deformed, contact: .diamond)
            case "push-up", "close-grip-push-up", "triceps-push-up", "pike-push-up", "box-push-up",
                 "wide-push-up", "dead-stop-push-up", "push-up-with-knee-drive", "wide-push-up-to-knee-to-elbow",
                 "push-up-hold", "bear-plank-to-push-up", "bear-push-up", "push-up-jack", "frog-jump", "press-up":
                checkHandContacts(mesh.vertices, deformed)
            case "plank-to-bear", "plank-to-bear-plank":
                checkHandContacts(mesh.vertices, deformed)
                #expect(min(low[7], low[8], low[16], low[17]) < 0.002)
                #expect(min(low[6], low[15]) > 0.02)
            case "uneven-push-up", "uneven-push-up-to-row":
                checkHandContacts(mesh.vertices, deformed, signs: [-1])
                #expect(max(low[8], low[17]) < 0.002, "Both toes anchor the offset press")
            case "swing-switch-burpee" where index == 1:
                checkHandContacts(mesh.vertices, deformed, signs: [-1])
                #expect(pose.sides[1].hand == .handle)
                #expect(abs(pose.sides[1].fingers.y - Double(motion.barShape.halfHeight)) < 0.001)
            case "burpee":
                if stop == motion.stops[2] {
                    #expect(low[2] < 0.012 && low[4] > low[2] + 0.01, "Lower the chest while keeping the face clear")
                }
            case "dumbbell-shoulder-press" where stop == motion.stops[2]:
                // With the arms overhead the jersey should follow the ribs,
                // not fan out past both shoulder joints.
                let chest = SIMD3<Float>(pose.chest)
                let ribs = deformed.filter { abs($0.y - chest.y + 0.08) < 0.016 }
                let width = try #require(ribs.map { abs($0.x - chest.x) }.max())
                #expect(width < 0.195)
            case "low-spiderman-plank", "spider-crunch":
                // The calf used to cut through the shorts at the deepest bend.
                let leg = pose.sides[1]
                let across = simd_normalize(SIMD3<Float>(leg.hip - leg.ankle))
                let calf = vertices.indices.filter { vertices[$0].x > 0 && (0.24...0.40).contains(vertices[$0].y) }
                let cuff = vertices.indices.filter { vertices[$0].x > 0.035 && (0.65...0.80).contains(vertices[$0].y) }
                let shinEdge = try #require(calf.map { simd_dot(deformed[$0], across) }.max())
                let hem = try #require(cuff.map { simd_dot(deformed[$0], across) }.min())
                #expect(shinEdge < hem, "\(name) at \(stop) needs space behind the knee")
            case "biceps-curl":
                // Thickness across the muscle belly in the plane of the curl.
                // At full flexion the old skin lost a centimetre here.
                for (side, limb) in pose.sides.enumerated() {
                    let sign: Float = side == 0 ? -1 : 1
                    let upper = simd_normalize(SIMD3<Float>(limb.elbow - limb.shoulder))
                    let lower = SIMD3<Float>(limb.wrist - limb.elbow)
                    let bend = simd_normalize(lower - simd_dot(lower, upper) * upper)
                    let section = vertices.indices.filter { abs(vertices[$0].x * sign - 0.374) < 0.012 }
                    let depths = section.map { simd_dot(deformed[$0], bend) }
                    let width = try #require(depths.max()) - #require(depths.min())
                    if index == 0 {
                        restingArms.append(width)
                    } else {
                        #expect((0.004...0.018).contains(width - restingArms[side]))
                    }
                }
            case "back-squat":
                // The plates, not the short grip, support the weight on the two shoulders.
                let shape = motion.barShape
                let inverse = try #require(motion.barTransforms(for: pose).first).inverse
                let normals = (0..<(shape.facets / 2)).map { face in
                    let angle = Float(face) * 2 * .pi / Float(shape.facets)
                    return SIMD2<Float>(sin(angle), cos(angle))
                }
                for sign: Float in [-1, 1] {
                    let nearest = vertices.indices.compactMap { i -> Float? in
                        let bind = vertices[i]
                        guard (0.11...0.28).contains(sign * bind.x), bind.y > 1.28 else { return nil }
                        let p = inverse * SIMD4(deformed[i], 1)
                        guard abs(sign * p.y - shape.plateCenter) <= shape.depth / 2 else { return nil }
                        return normals.map { abs(simd_dot(SIMD2(p.x, p.z), $0)) }.max()
                    }.min()
                    let gap = try #require(nearest) - shape.halfHeight
                    #expect((0...0.002).contains(gap), "Plate off the shoulder at \(stop)")
                }
            case "barbell-front-squat",
                 "hang-clean" where index == 3:
                // Both shoulders must support the horizontal bar while the chin clears it.
                let bar = try #require(pose.weight)
                func clearance(_ i: Int) -> Float {
                    let offset = deformed[i] - SIMD3<Float>(bar)
                    return hypot(offset.y, offset.z) - ExerciseMotion.BarShape.shaftRadius
                }
                let head = mesh.vertices.indices.filter { mesh.vertices[$0].y > 1.555 }
                let chin = try #require(head.map(clearance).min())
                #expect(chin > 0.003, "\(name) at \(stop)")
                for sign: Float in [-1, 1] {
                    let shoulder = mesh.vertices.indices.filter {
                        let p = mesh.vertices[$0]
                        return (0.12...0.27).contains(sign * p.x) && p.y > 1.38
                    }
                    let gap = try #require(shoulder.map(clearance).min())
                    #expect((0...0.003).contains(gap), "\(name) at \(stop)")
                }
            case "shrug" where index == 2:
                // The shoulder rises toward the neck. Compare the inner cuff
                // with points on the ribs at the same height and depth.
                for sign: Float in [-1, 1] {
                    let cuff = mesh.vertices.indices.filter {
                        let p = mesh.vertices[$0]
                        return (0.29...0.32).contains(sign * p.x) && p.y < 1.43
                    }
                    let ribs = mesh.vertices.indices.filter {
                        let p = mesh.vertices[$0]
                        return (0.11...0.18).contains(sign * p.x) && (1.26...1.38).contains(p.y)
                    }
                    var gap = Float.infinity
                    for i in cuff {
                        for j in ribs {
                            let delta = deformed[i] - deformed[j]
                            if simd_length(SIMD2(delta.y, delta.z)) < 0.003 {
                                gap = min(gap, sign * delta.x)
                            }
                        }
                    }
                    #expect((0...0.010).contains(gap), "Sleeve should stay just outside the ribs")
                }
            case "side-arm-raise":
                // Follow the same fabric below both armpits. The sleeve used
                // to pull it outward on the raise and pinch it on the return.
                let ribs = vertices.indices.filter { i in
                    let p = vertices[i]
                    return abs(p.y - 1.30) < 0.012 && abs(p.z) < 0.016 && (0.09...0.17).contains(abs(p.x))
                }
                let sides = ribs.map { deformed[$0].x }
                let width = try #require(sides.max()) - #require(sides.min())
                #expect((0.275...0.320).contains(width))
                // Track the same patch of cloth above each shoulder. The
                // external shoulder markers rise and converge in ULTRA raises.
                let shoulders = try [-1, 1].map { (sign: Float) in
                    let patch = mesh.vertices.indices.filter { i in
                        let p = mesh.vertices[i]
                        return (0.135...0.164).contains(sign * p.x) && p.y > 1.50 && abs(p.z) < 0.024
                    }
                    try #require(!patch.isEmpty)
                    let center = patch.reduce(SIMD3<Float>.zero) { $0 + deformed[$1] } / Float(patch.count)
                    let point = center - SIMD3<Float>(pose.chest)
                    return SIMD3(sign * point.x, point.y, point.z)
                }
                if stop == 0 {
                    restingShoulders = shoulders
                    let neck = mesh.vertices.indices.filter { i in
                        let p = mesh.vertices[i]
                        return (0.060...0.075).contains(abs(p.x)) && (1.49...1.55).contains(p.y)
                    }
                    let collar = try #require(neck.map { deformed[$0].y }.max())
                    let shoulder = try #require(deformed.filter { (0.19...0.21).contains(abs($0.x)) }.map(\.y).max())
                    #expect((0.030...0.068).contains(collar - shoulder))
                }
                guard stop == motion.stops[2] else { break }
                try #require(restingShoulders.count == 2)
                for (start, end) in zip(restingShoulders, shoulders) {
                    let travel = end - start
                    #expect((0.020...0.044).contains(travel.y))
                    #expect((0.025...0.055).contains(-travel.x))
                    #expect((0.010...0.042).contains(-travel.z))
                }
            case "bodyweight-squat":
                // The relaxed fingertips meet at chest level without crossing.
                let right = mesh.vertices.indices.filter { mesh.vertices[$0].x > 0.8 }
                let left = mesh.vertices.indices.filter { mesh.vertices[$0].x < -0.8 }
                let gap = try #require(right.map { deformed[$0].x }.min()) - #require(left.map { deformed[$0].x }.max())
                #expect((0...0.012).contains(gap))
                if stop == motion.stops[2] {
                    // The shorts used to flatten to a point as the thighs
                    // reached parallel. Measure along the tilted torso.
                    let depth = try #require(rear.map { index in
                        simd_dot(bones[0][3] - SIMD4(deformed[index], 1), bones[0][1])
                    }.max())
                    #expect((0.10...0.14).contains(depth), "Seat volume at the bottom of the squat")
                    let projection = try #require(rear.map { index in
                        simd_dot(bones[0][3] - SIMD4(deformed[index], 1), bones[0][2])
                    }.max())
                    #expect((0.115...0.135).contains(projection), "Hip contour in deep flexion")
                }
            case "incline-bench-push-up", "single-arm-decline-bench-push-up":
                // The free hand rests behind the hips. Compare the finger
                // pads with the back of the shorts along the pelvis normal.
                let pads = mesh.vertices.indices.filter { mesh.vertices[$0].x < -0.87 }
                let normal = SIMD3(bones[0][2].x, bones[0][2].y, bones[0][2].z)
                let hip = try #require(rear.map { simd_dot(deformed[$0], normal) }.min())
                let fingers = try #require(pads.map { simd_dot(deformed[$0], normal) }.max())
                #expect((0...0.003).contains(hip - fingers), "Resting hand in \(name)")
            case "dumbbell-bench-press":
                for bone in [0, 2, 4] {
                    #expect(abs(low[bone] - 0.4405) < 0.003, "Bench support at \(bone)")
                }
                for leg in pose.sides {
                    let thigh = simd_normalize(leg.hip - leg.knee)
                    let shin = simd_normalize(leg.ankle - leg.knee)
                    #expect(abs(simd_dot(thigh, shin)) < 0.1)
                    #expect(abs(simd_dot(simd_cross(thigh, shin), leg.toe - leg.ankle)) < 0.01)
                }
            case "elbow-plank-twist", "side-plank-crunch":
                #expect(max(low[7], low[8], low[11], low[13]) < 0.002)
                let temple = vertices.indices.filter { vertices[$0].x > 0.05 && vertices[$0].y > 1.59 }
                let hand = vertices.indices.filter { vertices[$0].x > 0.78 }
                let besideHead = hand.contains { i in
                    temple.contains { simd_distance_squared(deformed[i], deformed[$0]) < 0.008 * 0.008 }
                }
                #expect(besideHead, "Keep the hand beside the temple through the turn")
            case "side-plank", "side-plank-reach-through":
                #expect(max(low[13], low[28], low[16]) < 0.002)
            case "frog-squat":
                #expect(max(low[25], low[31]) < 0.003)
            case "crunch", "cross-crunch", "crunch-hold", "heel-tap", "heel-taps", "butterfly-crunch",
                 "oblique-heel-tap", "side-crunch-tap-and-hip-lift":
                #expect(min(low[1], low[2]) < 0.002, "\(name) back off mat")
                #expect(max(low[7], low[16]) < 0.002)
            case "frog-crunch":
                #expect(min(low[1], low[2]) < 0.002)
                #expect(min(low[7], low[16]) > 0.20)
            case "butterfly-sit-up":
                #expect(min(low[0], low[1], low[2]) < 0.002)
                #expect(max(low[7], low[16]) < 0.002)
            case "leg-raise", "double-leg-raise", "single-leg-raise", "alternating-leg-raise",
                 "scissor-kick", "flutter-kick", "bicycle":
                #expect(min(low[0], low[1], low[2]) < 0.002)
                #expect(max(low[13], low[22]) < 0.002)
                #expect(min(low[7], low[8], low[16], low[17]) > 0.06)
            case "reverse-crunch", "hip-lift", "tuck-to-hip-lift", "hip-lift-to-alternating-twist",
                 "reverse-crunch-with-flutter-kicks", "reverse-crunch-plus-hip-lift",
                 "reverse-crunch-to-hip-lift", "reverse-crunch-leg-drop", "straight-leg-reverse-crunch":
                #expect(max(low[2], low[4]) < 0.003)
                if name != "straight-leg-reverse-crunch" {
                    #expect(max(low[13], low[22]) < 0.003)
                }
                // Follow the same cloth between the shoulder blades as the pelvis rolls up.
                let patch = vertices.indices.filter { i in
                    let p = vertices[i]
                    return abs(p.x) < 0.11 && (1.36...1.40).contains(p.y) && p.z < -0.104
                }
                try #require(!patch.isEmpty)
                let position = patch.reduce(Float.zero) { $0 + deformed[$1].z } / Float(patch.count)
                if index == 0 { restingUpperBack = position }
                let start = try #require(restingUpperBack)
                #expect(abs(position - start) < 0.005, "\(name) slides the upper back")
            case "bicycle-crunch":
                let lumbar = deformed.filter { (-0.35 ... -0.22).contains($0.z) }
                #expect(lumbar.contains { $0.y < 0.003 })
                #expect(low[4] > 0.08)
                if stop == motion.stops[2] {
                    let gap = simd_distance(pose.sides[0].elbow, pose.sides[1].knee)
                    #expect((0.10...0.13).contains(gap))
                    #expect(pose.sides[0].shoulder.y - pose.sides[1].shoulder.y > 0.15)
                }
            case "knee-to-elbow":
                #expect(max(low[7], low[13]) < 0.002 && low[16] > 0.1)
            case "dead-bug", "abdominal-exercise", "dead-bug-to-leg-raise", "dead-bug-with-arm-pumps":
                #expect(max(low[2], low[4]) < 0.002)
                #expect(deformed.contains { abs($0.z) < 0.10 && $0.y < 0.002 }, "\(name) hip off mat")
            case "glute-bridge", "low-glute-bridge-march", "supine-heel-tap", "floor-press",
                 "glute-bridge-march", "dumbbell-chest-press", "chest-press":
                #expect(max(low[2], low[4]) < 0.003, "\(name) back or head off mat")
            case "supported-90-90-hip-switch":
                #expect(max(low[0], low[7], low[16], low[13], low[22]) < 0.003)
            case "half-kneeling-hip-flexor-stretch":
                #expect(max(low[6], low[16], low[17]) < 0.003)
            case "clamshell":
                checkHandContacts(mesh.vertices, deformed, signs: [1])
                #expect(max(low[7], low[10]) < 0.003)
            case "bodyweight-clamshell":
                #expect(max(low[5], low[7], low[10]) < 0.003)
                #expect((0...0.002).contains(low[67]), "Lower hem rests on mat")
            case "cat-camel", "easy-cat-camel":
                #expect(max(low[6], low[15], low[13], low[22]) < 0.003)
            case "easy-leg-swing", "bent-knee-hip-flexor-lift":
                #expect(max(low[7], low[8]) < 0.003)
                #expect(abs(low[13] - 1.019) < 0.003)
            default: break
            }
            for orbit in [-75.0,-37.5,0,37.5,75.0] {
                let (target,eye) = motion.camera(for: pose, orbit: orbit)
                let forward = simd_normalize(target-eye)
                let right = simd_normalize(simd_cross(forward,SIMD3<Float>(0,1,0)))
                let vertical = simd_cross(right,forward)
                var edges = SIMD4<Float>.zero
                for point in deformed {
                    let d = point - eye
                    let x = simd_dot(d,right), y = simd_dot(d,vertical)
                    edges = simd_max(edges, SIMD4(-x,x,-y,y) / simd_dot(d,forward))
                }
                for aspect in [331.0/300, 358.0/280, 358.0/136] {
                    let degrees = motion.verticalFieldOfView(aspect: aspect, orbit: orbit)
                    let slope = Float(tan(.pi * degrees / 360))
                    let frame = edges / SIMD4(Float(aspect), Float(aspect), 1, 1) / slope
                    #expect(frame.max() < 1, "\(name) clips at \(stop) and \(orbit)")
                    if orbit == 0 && stop == 0 && ["bodyweight-squat", "push-up", "glute-bridge"].contains(name) {
                        #expect(max(frame.x + frame.y, frame.z + frame.w) > 1.5, "\(name) fills under 75%")
                    }
                }
            }
            if measured[name] != nil { #expect(min(low[8],low[17]) < 0.002) }
            if stop == motion.stops[2] {
                switch name {
                case "hand-release-push-up":
                    #expect(low[2] < 0.003 && min(low[13],low[22]) > 0.04)
                case "dead-stop-push-up":
                    #expect(low[2] < 0.003, "Rest the chest on the mat with the hands planted")
                case "bird-dog":
                    #expect(low[6] < 0.005 && low[22] < 0.003)
                case "shoulder-tap", "plank-shoulder-tap", "plank-tap":
                    let patch: ClosedRange<Float> = name == "plank-tap" ? -0.92 ... -0.78 : -0.26 ... -0.16
                    let target = vertices.indices.filter { patch.contains(vertices[$0].x) }
                    let tips = vertices.indices.filter { vertices[$0].x > 0.89 }
                    let touches = tips.contains { i in
                        target.contains { simd_distance(deformed[i], deformed[$0]) < 0.003 }
                    }
                    #expect(touches, "\(name) should touch the opposite hand or shoulder")
                    #expect(low[13] < 0.002 && low[22] > 0.035)
                case "plank-up-down", "plank-transition", "up-down-plank", "commando-plank":
                    #expect(max(low[11],low[20]) < 0.005)
                case "plank-knee-tap":
                    #expect(max(low[28], low[34]) < 0.002)
                case "bear-plank":
                    #expect(min(low[28], low[34]) > 0.02 && max(low[28], low[34]) < 0.05)
                case "reverse-snow-angel":
                    #expect(max(low[1], low[2]) < 0.002)
                    #expect(min(low[13], low[22]) > 0.10)
                case "side-plank-dip":
                    #expect(max(low[7], low[8], low[11], low[13]) < 0.002, "Heel, toe, forearm and palm support the dip")
                    let gap = min(low[16], low[17]) - max(high[7], high[8])
                    #expect(abs(gap) < 0.002, "Stack the shoes on their edges")
                    for side in pose.sides {
                        #expect(simd_distance(side.hip, side.ankle) > 0.858)
                        #expect(side.toe.z < side.ankle.z, "Keep the soles facing away from the head")
                    }
                case "dead-bug":
                    #expect(deformed.contains { (-0.32 ... -0.20).contains($0.z) && $0.y < 0.002 })
                    #expect((0.022...0.1).contains(low[16]) && low[7] > 0.4)
                    #expect(low[13] > 0.02 && low[22] > 0.6)
                case "glute-bridge-march":
                    #expect(low[7] < 0.002 && low[16] > 0.28)
                case "supine-heel-tap":
                    #expect(low[16] < 0.002 && low[7] > 0.40)
                case "floor-press", "dumbbell-chest-press", "chest-press":
                    #expect(max(low[27], low[33]) < 0.003)
                case "kettlebell-deadlift":
                    let bell = try #require(motion.pose(at: stop).weight)
                    let shape = motion.bellShape
                    #expect(abs(Float(bell.y) + shape.center.y - shape.radii.y) < 0.001)
                case "renegade-row":
                    let arms = motion.pose(at: stop).sides
                    #expect(abs(arms[0].fingers.y - 0.084) < 0.001)
                    #expect(arms[1].fingers.y > 0.38)
                default: break
                }
            }
            if motion.id == "push-up" {
                #expect(max(low[13],low[22]) < 0.003)
                if stop == motion.stops[2] { #expect((0.03...0.04).contains(low[2])) }
            }
        }
    }
    for name in kneeChecks.keys {
        let travel = try #require(kneeTravel[name], "Missing knee transfer for \(name)")
        #expect(!travel.isEmpty, "\(name) lost knee contact")
        #expect(travel.allSatisfy { $0 < 0.002 }, "\(name) slides the planted knee")
    }
}
@Test func coachedMotionCoverage() throws {
    struct WeeklySourceRow: Decodable {
        struct Move: Decodable { let id: String }
        let programKind: String?
        let moves: [Move]
    }
    let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    let url = directory.appending(path: "../../../WeeklyAssets/WeeklyCatalog/source.json")
    let sources = try JSONDecoder().decode([WeeklySourceRow].self, from: Data(contentsOf: url))
    let rows = sources.filter { $0.programKind == "strength" || $0.programKind == "hiit" }
    let names = Set(rows.flatMap { $0.moves.map(\.id) })
    #expect(names.count >= 64)
    let days = try DayPlan(rules: [:])
    let dayWorkoutIDs = Set(days.rules.values.filter { !$0.kinds.isEmpty }.map(\.exerciseID))
    let dayWarmupOnlyIDs = Set(days.rules.values.filter { $0.kinds.isEmpty }.map(\.exerciseID))
    let bank = try UnifiedRuleBank.bundled()
    let required = names.union(dayWorkoutIDs).union(bank.zone2IDs).union(RoutineCardMetadata.primaryZone2IDs)
    let workouts = Set(ExerciseMotion.library.values.filter { !$0.warmupOnly }.map(\.id))
    #expect(required.subtracting(workouts) == [])
    for rule in bank.moves.values {
        let motion = try #require(ExerciseMotion.library[rule.exerciseID])
        // The mat depicts floor work and is optional in the coaching rules.
        let requiredGear = RoutineCardMetadata.requiredEquipment(cardGear: motion.demoEquipment, moveIDs: [], rules: [:])
        #expect(requiredGear.subtracting(["Mat"]).isSubset(of: rule.requiredEquipment), "\(rule.exerciseID)")
    }
    #expect(dayWarmupOnlyIDs.allSatisfy { ExerciseMotion.library[ExerciseMotion.warmupVariants[$0] ?? $0] != nil })
    #expect(Set(["glute-bridge", "plank", "burpee"]).isSubset(of: workouts))
    for name in ExerciseMotion.library.keys {
        let motion = try #require(ExerciseMotion.library[name])
        #expect(motion.cues.count == 4 && motion.stops.count == 4)
        #expect(motion.stops == motion.stops.sorted() && Set(motion.stops).count == 4)
        let first = motion.pose(at: 0)
        let last = motion.pose(at: 1, mirrored: motion.alternating)
        var error = 0.0
        for (a,b) in zip(first.sides,last.sides) {
            #expect(simd_distance(a.wrist,b.wrist) < 0.001, "\(name) hand jump")
            #expect(simd_distance(a.ankle,b.ankle) < 0.001, "\(name) foot jump")
        }
        for frame in 0...120 {
            for side in motion.pose(at: Double(frame)/120).sides {
                error = max(error, abs(simd_distance(side.shoulder,side.elbow)-0.30),
                            abs(simd_distance(side.wrist,side.elbow)-0.28),
                            abs(simd_distance(side.hip,side.knee)-0.43),
                            abs(simd_distance(side.ankle,side.knee)-0.43))
            }
        }
        #expect(error < 0.001, "\(name) segment error \(error)")
    }
}
#endif

@Test func pressAndPlankHandOrientation() throws {
    let arnold = try #require(ExerciseMotion.library["arnold-press"])
    let initial = AthleteRig.transforms(arnold.pose(at: 0))
    let overhead = AthleteRig.transforms(arnold.pose(at: 0.5))
    for hand in [13,22] {
        #expect(initial[hand].columns.1.z > 0.99)
        #expect(overhead[hand].columns.1.z < -0.99)
    }
    let plank = try #require(ExerciseMotion.library["plank-up-down"])
    #expect(plank.pose(at: 0.125).sides[1].wrist.y > 0.11)
    #expect(plank.pose(at: 0.375).sides[0].wrist.y > 0.11)
    for (name,motion) in ExerciseMotion.library {
        for frame in 0...30 {
            let pose = motion.pose(at: Double(frame)/30)
            let transforms = AthleteRig.transforms(pose)
            for (index,side) in pose.sides.enumerated() {
                guard let axis = side.gripAxis else { continue }
                let normal = transforms[index == 0 ? 13 : 22].columns.1
                let handle = SIMD4(SIMD3<Float>(axis),0)
                #expect(abs(simd_dot(handle,normal)) < 0.001, "\(name) handle normal")
            }
        }
    }
}

@Test func proneArmSweepTurnsBothPalmsUpAtTheHips() throws {
    let sweep = try #require(ExerciseMotion.library["reverse-snow-angel"])
    let reach = sweep.pose(at: 0)
    let wide = sweep.pose(at: 0.25)
    let finish = sweep.pose(at: 0.5)
    for index in 0...1 {
        let hand = index == 0 ? 13 : 22
        #expect(reach.sides[index].fingers.z > reach.head.z)
        #expect(finish.sides[index].fingers.z < finish.pelvis.z)
        #expect(AthleteRig.transforms(reach)[hand].columns.1.y > 0.95)
        #expect(AthleteRig.transforms(wide)[hand].columns.2.y > 0.95)
        #expect(AthleteRig.transforms(finish)[hand].columns.1.y < -0.95)
    }
}

@Test func warmupVariantsStaySeparateWhenInstallingContent() throws {
    let supplements = ExerciseMotion.warmupVariants
    let ids: Set<String> = ["leg-swing", "bent-knee-hip-flexor-lift", "cat-camel", "dead-bug",
                            "bodyweight-clamshell", "supported-90-90-hip-switch", "march-in-place",
                            "half-kneeling-hip-flexor-stretch", "glute-bridge-march"]
    #expect(Set(supplements.keys) == ids)
    let earlier = ExerciseMotion.library.filter { !$0.value.warmupOnly }
    let installed = try ExerciseMotion.installed(earlier)
    #expect(Set(installed.keys) == Set(ExerciseMotion.library.keys))
    #expect(installed["glute-bridge"]?.warmupOnly == false)
    for name in ["leg-swing", "cat-camel"] {
        let key = try #require(supplements[name])
        #expect(installed[name]?.warmupOnly == false)
        #expect(installed[key]?.warmupOnly == true)
    }
    #expect(installed["leg-swing"]?.surface == .wall)
    let wrongVariant = try #require(earlier["glute-bridge"])
    #expect(throws: (any Error).self) { try ExerciseMotion.installed(["leg-swing": wrongVariant]) }
}

@Test func warmupSupportsStayPlantedWhileHipsMove() throws {
    let clips = ExerciseMotion.library
    let stretch = try #require(clips["half-kneeling-hip-flexor-stretch"])
    let start = stretch.pose(at: 0)
    let advanced = stretch.pose(at: 0.5)
    #expect((0.04...0.09).contains(advanced.pelvis.z - start.pelvis.z))
    #expect(abs(advanced.chest.z - advanced.pelvis.z) < 0.03)
    #expect(start.sides[0].knee == advanced.sides[0].knee)
    #expect(start.sides[1].ankle == advanced.sides[1].ankle)
    let change = try #require(clips["supported-90-90-hip-switch"])
    let clam = try #require(clips["bodyweight-clamshell"])
    let swingID = try #require(ExerciseMotion.warmupVariants["leg-swing"])
    let swing = try #require(clips[swingID])
    let lift = try #require(clips["bent-knee-hip-flexor-lift"])
    #expect(swing.supported && lift.supported)
    #expect(swing.pose(at: 0.25).sides[1].ankle.z > 0.35)
    #expect(swing.pose(at: 0.75).sides[1].ankle.z < -0.22)
    let leg = lift.pose(at: 0.5).sides[1]
    #expect(abs(leg.hip.y - leg.knee.y) < 0.08 && leg.knee.y - leg.ankle.y > 0.40)
    for side in 0...1 {
        let a = change.pose(at: 0.25).sides[side]
        let b = change.pose(at: 0.75).sides[side]
        #expect(a.knee.x > 0 && b.knee.x < 0)
        #expect(a.wrist == b.wrist && a.ankle.z == b.ankle.z)
        let closed = clam.pose(at: 0).sides[side]
        let open = clam.pose(at: 0.5).sides[side]
        #expect(closed.hip == open.hip && closed.ankle == open.ankle)
    }
    #expect(clam.pose(at: 0.5).sides[1].knee.y - clam.pose(at: 0).sides[1].knee.y > 0.20)
}

@Test func unilateralWarmupsShowTheOtherLimbAndSupport() throws {
    let names = ["bodyweight-clamshell", "half-kneeling-hip-flexor-stretch", "bent-knee-hip-flexor-lift", "leg-swing"]
    for name in names {
        let key = try #require(ExerciseMotion.warmupVariants[name])
        let clip = try #require(ExerciseMotion.library[key])
        let time = name == "leg-swing" ? 0.25 : 0.5
        let first = clip.pose(at: time)
        let second = clip.pose(at: time, mirrored: true)
        let reflection = SIMD3<Double>(-1, 1, 1)
        #expect(first.sides[1].knee * reflection == second.sides[0].knee, "\(name)")
        #expect(first.sides[0].wrist * reflection == second.sides[1].wrist, "\(name)")
        #expect(clip.camera(for: first, orbit: 0).eye.x == -clip.camera(for: second, orbit: 0).eye.x)
    }
}

@Test func timedWarmupsFinishEachSideBeforeChangingStance() throws {
    let library = ExerciseMotion.library
    let stretch = try #require(library["half-kneeling-hip-flexor-stretch"])
    for seconds in [45, 60] {
        let half = Double(seconds) / 2
        for elapsed in [5.5, half - 7, half + 7, Double(seconds) - 5.5] {
            let frame = try #require(stretch.timedSet(elapsed: elapsed, seconds: seconds))
            #expect(!frame.switching && frame.position.progress == 0.5)
            #expect(frame.position.mirrored == (elapsed > half))
        }
        let change = try #require(stretch.timedSet(elapsed: half, seconds: seconds))
        #expect(change.switching && change.position.progress == 0)
    }
    for name in ["bent-knee-hip-flexor-lift", "bodyweight-clamshell"] {
        let clip = try #require(library[name])
        for start in [0.0, 30.0] {
            let positions = try (0...300).map { i in
                try #require(clip.timedSet(elapsed: start + Double(i) / 10, seconds: 60)).position
            }
            let lifts = zip(positions, positions.dropFirst()).filter { $0.progress < 0.5 && $1.progress >= 0.5 }
            #expect((6...10).contains(lifts.count))
            #expect(lifts.allSatisfy { $0.1.mirrored == (start > 0) })
            #expect(positions.first?.progress == 0 && positions.last?.progress == 0)
        }
    }
    let birdDog = try #require(library["bird-dog"])
    #expect(birdDog.timedSet(elapsed: 25, seconds: 50) == nil)
}

@Test func warmupSpineAndAlternatingFeet() throws {
    let catID = try #require(ExerciseMotion.warmupVariants["cat-camel"])
    let cat = try #require(ExerciseMotion.library[catID])
    let rounded = AthleteRig.transforms(cat.pose(at: 0.25))
    let extended = AthleteRig.transforms(cat.pose(at: 0.75))
    #expect(rounded[1].columns.3.y - extended[1].columns.3.y > 0.05)
    #expect(extended[4].columns.3.y - rounded[4].columns.3.y > 0.15)
    let marchID = try #require(ExerciseMotion.warmupVariants["glute-bridge-march"])
    let tapID = try #require(ExerciseMotion.warmupVariants["dead-bug"])
    let march = try #require(ExerciseMotion.library[marchID])
    let tap = try #require(ExerciseMotion.library[tapID])
    let base = march.pose(at: 0)
    for mirror in [false, true] {
        let side = mirror ? 0 : 1
        let hold = march.pose(at: 0.5, mirrored: mirror)
        #expect(hold.pelvis == base.pelvis && hold.sides[0].hip.y == hold.sides[1].hip.y)
        let rise = hold.sides[side].ankle.y - base.sides[side].ankle.y
        #expect((0.024...0.027).contains(rise))
        #expect(hold.sides[1 - side].ankle == base.sides[1 - side].ankle)
        let lowered = tap.pose(at: 0.5, mirrored: mirror)
        let leg = lowered.sides[side]
        #expect(abs(simd_dot(leg.hip - leg.knee, leg.ankle - leg.knee)) < 0.001)
        #expect(leg.ankle.y < 0.11 && lowered.sides[1 - side].ankle.y > 0.52)
    }
}

@Test func fullRangeAlternativesKeepTheirOppositeSupports() throws {
    let bug = try #require(ExerciseMotion.library["dead-bug"])
    let bridge = try #require(ExerciseMotion.library["glute-bridge-march"])
    let march = try #require(ExerciseMotion.library["march-in-place"])
    for mirrored in [false, true] {
        let moving = mirrored ? 0 : 1
        let other = 1 - moving
        let reach = bug.pose(at: 0.5, mirrored: mirrored)
        #expect(reach.sides[moving].ankle.z > 0.82)
        #expect(reach.sides[other].wrist.z < -1.05)
        #expect(reach.sides[moving].wrist.y > 0.65)
        let lift = bridge.pose(at: 0.5, mirrored: mirrored)
        #expect(lift.pelvis == bridge.pose(at: 0).pelvis)
        #expect(lift.sides[moving].knee.y > lift.pelvis.y + 0.38)
        #expect(lift.sides[other].ankle == bridge.pose(at: 0).sides[other].ankle)
        let step = march.pose(at: 0.5, mirrored: mirrored)
        #expect(step.sides[moving].knee.y > step.pelvis.y - 0.15)
        #expect(step.sides[other].wrist.z > step.sides[moving].wrist.z + 0.45)
    }
}

@Test func pulloverRotatesOneBellWhileBothHandsStayOnTheHorns() throws {
    let motion = try #require(ExerciseMotion.library["kettlebell-pullover"])
    let top = try #require(motion.kettlebells(for: motion.pose(at: 0)).first)
    let overhead = try #require(motion.kettlebells(for: motion.pose(at: 0.53)).first)
    #expect(abs(simd_dot(top[1], overhead[1])) < 0.2)
    for frame in 0...60 {
        let pose = motion.pose(at: Double(frame) / 60)
        let bells = motion.kettlebells(for: pose)
        #expect(bells.count == 1)
        let bell = try #require(bells.first)
        let center = bell * SIMD4(motion.bellShape.center, 1)
        let weight = try #require(pose.weight)
        #expect(simd_distance(center, SIMD4(SIMD3<Float>(weight), 1)) < 0.001)
        for (index, side) in pose.sides.enumerated() {
            let hand = bell.inverse * SIMD4(SIMD3<Float>(side.fingers), 1)
            let expectedX: Float = index == 0 ? -0.122 : 0.122
            #expect(simd_distance(hand, SIMD4(expectedX, -0.061, 0, 1)) < 0.001)
            let axis = try #require(side.gripAxis)
            #expect(simd_dot(bell[1], SIMD4(SIMD3<Float>(axis), 0)) > 0.999)
        }
    }
}

@Test func swingPivotsAtTheGripAndTracksTheBellCenter() throws {
    let swing = try #require(ExerciseMotion.library["kettlebell-swing"])
    let bar = try #require(ExerciseMotion.library["dumbbell-swing"])
    for sample in 0...60 {
        let progress = Double(sample) / 60
        let pose = swing.pose(at: progress)
        let weight = try #require(pose.weight)
        let bell = try #require(swing.kettlebells(for: pose).first)
        let grip = (pose.sides[0].fingers + pose.sides[1].fingers) / 2
        #expect(simd_distance(bell[3], SIMD4(SIMD3<Float>(grip), 1)) < 0.001)
        let center = bell * SIMD4(swing.bellShape.center, 1)
        #expect(simd_distance(center, SIMD4(SIMD3<Float>(weight), 1)) < 0.001)
        #expect(swing.barTransforms(for: pose).isEmpty)

        let lift = bar.pose(at: progress)
        let dumbbell = try #require(bar.barTransforms(for: lift).first)
        for side in lift.sides {
            let hand = dumbbell.inverse * SIMD4(SIMD3<Float>(side.fingers), 1)
            #expect(simd_length(SIMD2(hand.x, hand.z)) < 0.001)
            #expect(abs(hand.y) + 0.05 < bar.barShape.halfGrip)
        }
    }
}

@Test func turnoverKeepsTheHandleInThePalmAsTheBellRollsAroundIt() throws {
    for name in ["kettlebell-snatch", "kettlebell-clean", "kettlebell-clean-and-press",
                 "kettlebell-jerk", "kettlebell-curl"] {
        let motion = try #require(ExerciseMotion.library[name])
        for frame in 0...120 {
            let pose = motion.pose(at: Double(frame) / 120)
            let arm = pose.sides[1]
            let axis = try #require(arm.gripAxis)
            let target = try #require(pose.weight)
            let bells = motion.kettlebells(for: pose)
            try #require(bells.count == 1)
            let bell = bells[0]
            let center = bell * SIMD4(motion.bellShape.center, 1)
            #expect(abs(simd_determinant(bell) - 1) < 0.001)
            #expect(simd_distance(center, SIMD4(SIMD3<Float>(target), 1)) < 0.001)
            #expect(simd_distance(bell[3], SIMD4(SIMD3<Float>(arm.fingers), 1)) < 0.001)
            #expect(abs(simd_dot(bell[0], SIMD4(SIMD3<Float>(axis), 0))) > 0.999)
        }
    }
    let press = try #require(ExerciseMotion.library["kettlebell-press"])
    for frame in 0...60 {
        let pose = press.pose(at: Double(frame) / 60)
        let bells = press.kettlebells(for: pose)
        try #require(bells.count == 2)
        for (bell, arm) in zip(bells, pose.sides) {
            #expect(simd_distance(bell[3], SIMD4(SIMD3<Float>(arm.fingers), 1)) < 0.001)
        }
    }
}

@Test func overheadBellTravelsOutsideTheForearm() throws {
    let press = try #require(ExerciseMotion.library["kettlebell-overhead-press"])
    for sample in 0...60 {
        let pose = press.pose(at: Double(sample) / 60)
        let bell = try #require(press.kettlebells(for: pose).first)
        let center = bell * SIMD4(press.bellShape.center, 1)
        #expect(center.x > Float(pose.sides[1].wrist.x) + 0.04)
        #expect(abs(simd_determinant(bell) - 1) < 0.001)
    }
    let start = press.pose(at: 0)
    let top = press.pose(at: 0.477)
    let arm = top.sides[1]
    #expect(arm.wrist.y - start.sides[1].wrist.y > 0.5)
    #expect(simd_distance(arm.wrist, arm.shoulder) > 0.579)
    for (pose, support) in [(start, start.sides[1].elbow), (top, arm.shoulder)] {
        let bell = try #require(press.kettlebells(for: pose).first)
        let center = bell * SIMD4(press.bellShape.center, 1)
        let offset = SIMD2(Double(center.x) - support.x, Double(center.z) - support.z)
        #expect(simd_length(offset) < 0.015)
    }
}

@Test func singleKettlebellStaysWithTheLoadedHand() throws {
    for name in ["kettlebell-row", "kettlebell-squat", "kettlebell-overhead-press"] {
        let motion = try #require(ExerciseMotion.library[name])
        for mirrored in [false, true] {
            let pose = motion.pose(at: 0.5, mirrored: mirrored)
            let bells = motion.kettlebells(for: pose)
            try #require(bells.count == 1)
            let bell = bells[0].columns.3
            let active = name == "kettlebell-row" ? pose.sides.min { $0.fingers.z < $1.fingers.z }
                                                    : pose.sides.max { $0.fingers.y < $1.fingers.y }
            let hand = try #require(active)
            #expect(simd_distance(bell, SIMD4(SIMD3<Float>(hand.fingers), 1)) < 0.001, "\(name) \(mirrored)")
        }
    }
}

@Test func oneBellPressUsesTheCorrectFreeHand() throws {
    for (id, freeHand) in [("strict-press", AthletePose.Side.Hand.fist), ("z-press", .relaxed)] {
        let motion = try #require(ExerciseMotion.library[id])
        for stop in motion.stops {
            let pose = motion.pose(at: stop)
            #expect(pose.sides.map(\.hand) == [freeHand, .handle])
            #expect(motion.kettlebells(for: pose).count == 1)
        }
    }
}

@Test func pairedKettlebellsTrackStackedWrists() throws {
    let motion = try #require(ExerciseMotion.library["floor-press"])
    for i in 0...60 {
        let pose = motion.pose(at: Double(i) / 60)
        let bells = motion.kettlebells(for: pose)
        try #require(bells.count == 2)
        let hands = AthleteRig.transforms(pose)
        for (index, arm) in pose.sides.enumerated() {
            let bell = bells[index]
            let center = bell * SIMD4(0, -0.158, 0, 1)
            #expect(abs(simd_determinant(bell) - 1) < 0.0001)
            #expect(simd_distance(bell.columns.3, SIMD4(SIMD3<Float>(arm.fingers), 1)) < 0.001)
            #expect(arm.wrist.y - arm.elbow.y > 0.279)
            #expect(abs(center.x) - abs(Float(arm.wrist.x)) > 0.10)
            let knuckles = hands[index == 0 ? 13 : 22][1]
            #expect(simd_dot(center - bell.columns.3, knuckles) > 0.10, "Bell rests behind the hand")
        }
    }
}

@Test func loadedWalkKeepsTheSameGripAndMatchesBothStepsToTheLane() throws {
    for (id, count) in [("suitcase-carry", 1), ("rack-carry", 1), ("overhead-carry", 1), ("kettlebell-farmer-carry", 2)] {
        let motion = try #require(ExerciseMotion.library[id])
        #expect(motion.alternating == (count == 2))
        for step in 0...1 {
            let mirror = motion.alternating && step == 1
            let early = motion.alternating ? 0.22 : (Double(step) + 0.22) / 2
            let late = motion.alternating ? 0.62 : (Double(step) + 0.62) / 2
            let first = motion.pose(at: early, mirrored: mirror)
            let last = motion.pose(at: late, mirrored: mirror)
            let start = try #require(motion.lane(at: early))
            let end = try #require(motion.lane(at: late))
            let leg = 1 - step
            let ankleTravel = first.sides[leg].ankle.z - last.sides[leg].ankle.z
            #expect(abs(start.phase - 0.22) < 0.0001)
            #expect(abs(ankleTravel - Double(start.step * (end.phase - start.phase))) < 0.001)
            #expect(motion.kettlebells(for: first).count == count)
            #expect(first.sides[1].hand == .handle)
            #expect(first.sides[0].hand == (count == 2 ? .handle : .relaxed))
        }
    }
}

@Test func walkingRollsFromHeelToToeOverTheMovingGround() throws {
    let walk = try #require(ExerciseMotion.library["walking"])
    let travel = Double(try #require(walk.stepLength))
    #expect((1.25...1.55).contains(travel / walk.duration))
    for mirror in [false, true] {
        let leg = mirror ? 0 : 1
        let landing = walk.pose(at: 0, mirrored: mirror)
        #expect(landing.sides[leg].toe.y > 0.09)
        #expect(landing.sides[1 - leg].toe.y < 0.037)
        let early = walk.pose(at: 0.22, mirrored: mirror).sides[leg]
        let late = walk.pose(at: 0.62, mirrored: mirror).sides[leg]
        #expect(abs(early.ankle.z - late.ankle.z - travel * 0.40) < 0.001)
        let push = walk.pose(at: 1, mirrored: mirror).sides[leg]
        #expect(push.ankle.y > 0.11 && push.toe.y < 0.037)
        #expect(abs(late.toe.z - push.toe.z - travel * 0.38) < 0.001)
    }
}

@Test func groundedStepsMatchTheirDemonstratedVariations() throws {
    let march = try #require(ExerciseMotion.library["high-knee-march"])
    let easyID = try #require(ExerciseMotion.warmupVariants["march-in-place"])
    let easy = try #require(ExerciseMotion.library[easyID])
    let side = try #require(ExerciseMotion.library["side-step"])
    let touch = try #require(ExerciseMotion.library["step-touch"])
    let shuffle = try #require(ExerciseMotion.library["lateral-shuffle"])
    let times = (0...60).map { Double($0) / 60 }
    for time in times {
        let tall = march.pose(at: time)
        #expect(tall.sides.allSatisfy { $0.wrist.y > tall.head.y })
        let low = easy.pose(at: time)
        #expect(low.sides.allSatisfy { $0.wrist.y < $0.shoulder.y })
    }
    #expect(march.pose(at: 0.5).sides[1].knee.y > easy.pose(at: 0.5).sides[1].knee.y + 0.20)
    let level = side.pose(at: 0).pelvis.y
    let wrists = times.map { side.pose(at: $0) }.map { $0.sides[1].wrist - $0.sides[1].shoulder }
    #expect(times.allSatisfy { abs(side.pose(at: $0).pelvis.y - level) < 0.035 })
    #expect(wrists.allSatisfy { $0.x > 0.54 })
    #expect(wrists[15].y - wrists[45].y > 0.12)
    #expect(wrists[0].z - wrists[30].z > 0.12)

    let tap = touch.pose(at: 1).sides
    let wide = touch.pose(at: 0.5).sides
    #expect(tap[1].toe.x - tap[0].toe.x < 0.22 && wide[1].toe.x - wide[0].toe.x > 0.60)
    #expect(tap[1].toe == wide[1].toe)
    #expect(shuffle.pose(at: 1).pelvis.x - shuffle.pose(at: 0).pelvis.x > 0.60)
    #expect(times.allSatisfy {
        let feet = shuffle.pose(at: $0).sides
        return feet[0].toe.x + 0.15 < feet[1].toe.x
    })
}

@Test func cardioTransfersAndHandPlants() throws {
    for move in cardio {
        let motion = try #require(ExerciseMotion.library[move])
        let start = motion.pose(at: 0)
        var supportSlip = 0.0
        var minFoldDistance = Double.infinity
        var armClearance = Double.infinity
        var airborne = 0.0
        for frame in 0...120 {
            let pose = motion.pose(at: Double(frame)/120)
            airborne = max(airborne,min(pose.sides[0].toe.y,pose.sides[1].toe.y)-0.036)
            let leg = pose.sides[1]
            if move == "skater-step" && leg.toe.y > 0.04 {
                supportSlip = max(supportSlip, simd_distance(pose.sides[0].ankle, start.sides[0].ankle))
            }
            if (move == "jump-squat" || move == "squat-to-overhead-reach") && leg.wrist.y < leg.hip.y {
                // The jump swings outside the thighs. The floor reach passes
                // in front of them, then between the knees.
                let offset = leg.wrist - leg.hip
                let clearance = move == "jump-squat" ? offset.x : max(offset.x, offset.z)
                armClearance = min(armClearance, clearance)
            }
            if move == "mountain-climber" {
                minFoldDistance = min(minFoldDistance, simd_distance(leg.hip, leg.ankle))
                #expect(pose.sides[0].wrist == start.sides[0].wrist)
                #expect(pose.sides[1].wrist == start.sides[1].wrist)
            }
        }
        #expect(supportSlip < 0.001)
        if move == "jump-squat" || move == "squat-to-overhead-reach" { #expect(armClearance > 0.17 && armClearance.isFinite) }
        let peak = motion.pose(at: 0.5)
        switch move {
        case "high-knee", "jumping-jack", "jump-squat", "skater": #expect(airborne > 0.07)
        case "jog-in-place": #expect(airborne > 0.008 && airborne < 0.035)
        case "mountain-climber":
            #expect(peak.sides[1].knee.z > 0.4)
            #expect(minFoldDistance > 0.22)
        case "front-kick": #expect(peak.sides[1].ankle.z > 0.79)
        case "side-kick": #expect(peak.sides[1].ankle.x > 0.78)
        case "cross-punch", "pivot-punch", "punch", "overhead-punch", "double-punch":
            let hit = motion.pose(at: move == "double-punch" ? 0.25 : 0.5)
            #expect(hit.sides[1].hip.z - hit.sides[0].hip.z > 0.04)
            #expect(simd_distance(hit.sides[1].shoulder, hit.sides[1].wrist) > 0.53)
            #expect(AthleteRig.transforms(hit)[4].columns.2.z > 0.97)
        default: #expect(airborne < 0.003)
        }
    }
}

@Test func turnsAndKicksKeepTheBallOfTheFootPlanted() throws {
    let pivot = try #require(ExerciseMotion.library["pivot-punch"])
    let first = pivot.pose(at: 0).sides[1]
    let turn = pivot.pose(at: 0.5).sides[1]
    #expect(first.toe == turn.toe)
    #expect(turn.ankle.x > first.ankle.x + 0.07 && turn.ankle.y > first.ankle.y + 0.06)
    for key in ["front-kick", "side-kick"] {
        let motion = try #require(ExerciseMotion.library[key])
        for mirror in [false, true] {
            let leg = mirror ? 0 : 1
            let peak = motion.pose(at: 0.5, mirrored: mirror)
            #expect(simd_distance(peak.sides[leg].ankle, peak.sides[leg].hip) > 0.84)
            for t in [0.30, 0.70] {
                let bent = motion.pose(at: t, mirrored: mirror).sides
                #expect(bent[1 - leg].toe == peak.sides[1 - leg].toe)
                #expect(simd_distance(bent[leg].ankle, bent[leg].hip) < 0.55)
                #expect(bent[leg].knee.y > bent[1 - leg].knee.y + 0.30)
            }
        }
    }
}

#if os(macOS)
import CryptoKit

private func legacyMotions(_ ids: [String], warmupFor: String? = nil) throws -> [String: ExerciseMotion] {
    // Two uncompressed frames. The oldest packs predate rigVersion and warmupFor.
    let warmup = warmupFor.map { #","rigVersion":2,"warmupFor":"\#($0)""# } ?? ""
    let entries = ids.map { id in
        """
        {"id":"\(id)","duration":3,"stops":[0,0.25,0.5,1],"cues":["a","b","c","d"],
          "alternating":false,"hasMirror":false,"prop":"none","surface":"floor",
          "matOffset":0,"azimuth":0,"rearMargin":0,"count":2\(warmup)}
        """
    }
    var metadata = Data("[\(entries.joined(separator: ","))]".utf8)
    metadata += Data(repeating: 32, count: (4 - metadata.count % 4) % 4)
    var data = Data("WBMP".utf8)
    data += [UInt32(1), UInt32(metadata.count)].withUnsafeBytes { Data($0) }
    data += metadata
    var frame = [Float](repeating: 0, count: 76)
    frame[1] = 0.925
    frame[75] = 3
    for _ in entries { data += (frame + frame).withUnsafeBytes { Data($0) } }
    data += Data(SHA256.hash(data: data))

    return try ExerciseMotion.decode(data)
}

@Test func earlierWarmupAtCatalogIDCannotReplaceWorkout() throws {
    let old = try legacyMotions(["dead-bug"], warmupFor: "dead-bug")
    let installed = try ExerciseMotion.installed(old)
    let warmup = try #require(ExerciseMotion.warmupVariants["dead-bug"])
    #expect(installed["dead-bug"]?.warmupOnly == false)
    #expect(installed[warmup]?.warmupOnly == true)
    let wrong = try legacyMotions(["dead-bug"], warmupFor: "leg-swing")
    #expect(throws: CocoaError.self) { try ExerciseMotion.installed(wrong) }
    let mismatched = try AthleteMesh(data: legacyTriangle().data)
    #expect(throws: CocoaError.self) { try ExerciseMotion.installed(old, athlete: mismatched) }
}

@Test(arguments: [false, true])
func legacyPackKeepsCorrectedBundledClips(withMesh: Bool) throws {
    let original = try legacyMotions(["hand-walkout", "staggered-push-up"])
    #expect(original["hand-walkout"]?.rigVersion == .original)
    let athlete = withMesh ? try AthleteMesh(data: legacyTriangle().data) : nil
    let motions = try ExerciseMotion.installed(original, athlete: athlete)
    #expect(Set(motions.keys) == Set(ExerciseMotion.library.keys))
    let plank = try #require(motions["hand-walkout"])
    let inchworm = try #require(motions["inchworm-walkout"])
    #expect(plank.rigVersion == .articulated)
    #expect(plank.pose(at: 0).pelvis.y < 0.55)
    #expect(inchworm.pose(at: 0).pelvis.y > 0.85)
    #expect(motions["staggered-push-up"]?.alternating == true)
}

@Test func legacyAdditionNeedsItsOwnMesh() throws {
    let addition = try legacyMotions(["legacy-only"])
    #expect(throws: CocoaError.self) { try ExerciseMotion.installed(addition) }
    let athlete = try AthleteMesh(data: legacyTriangle().data)
    let motions = try ExerciseMotion.installed(addition, athlete: athlete)
    #expect(motions["legacy-only"]?.rigVersion == .original)
}

@Test func sideCrunchBendsTowardTheTopHipWithoutRollingThePelvis() throws {
    let demo = try #require(ExerciseMotion.library["side-crunch"])
    let start = AthleteRig.transforms(demo.pose(at: 0))
    let peak = AthleteRig.transforms(demo.pose(at: 0.5))
    #expect(simd_dot(start[0].columns.1, peak[0].columns.1) > 0.999)
    let ribs = peak[2].columns.1
    #expect(simd_dot(ribs, peak[0].columns.0) > 0.3)
    #expect(abs(simd_dot(ribs, peak[0].columns.2)) < 0.01)
}

@Test func compressedMotionRestoresCoordinatesAndRejectsMalformedStreams() throws {
    // Two frames from the independent Python encoder. The off-centre camera
    // stays fixed when the hips exchange sides and the shoe axes rotate.
    let stream = try #require(Data(base64Encoded:
        "eJxjYBgFJIED6AINDA4UGKcA1E88SACqxnAAEDgw2GGI7WOwxyJKHLAHwn0kqbdDU28PdRcAybwIcA=="))
    func pack(_ bytes: Data, version: UInt32 = 2, frames: Int = 2, extra: String = "",
              prop: String = "none", surface: String = "floor", alternating: Bool = true) -> Data {
        var metadata = Data("""
        [{"id":"example","duration":3,"stops":[0,0.25,0.5,1],"cues":["a","b","c","d"],
          "alternating":\(alternating),"hasMirror":true,"prop":"\(prop)","surface":"\(surface)",
          "matOffset":0,"azimuth":0,"rearMargin":0,"count":\(frames)\(extra)}]
        """.utf8)
        metadata += Data(repeating: 32, count: (4 - metadata.count % 4) % 4)
        var data = Data("WBMP".utf8)
        data += [version, UInt32(metadata.count)].withUnsafeBytes { Data($0) }
        data += metadata
        data += [UInt32(bytes.count)].withUnsafeBytes { Data($0) }
        data += bytes
        return data + SHA256.hash(data: data)
    }
    for extra in [
        #","lateralBend":[0,0]"#,
        #","rigVersion":2,"lateralBend":[0]"#,
        #","rigVersion":2,"lateralBend":[0,2]"#,
        #","rigVersion":2,"spineBend":[0,0],"lateralBend":[0,0]"#
    ] {
        #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, extra: extra)) }
    }
    let articulated = #","rigVersion":2"#
    let slam = try ExerciseMotion.decode(pack(stream, extra: articulated, prop: "slamBall"))
    #expect(slam["example"]?.demoEquipment == ["Slam Ball"])
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, prop: "slamBall")) }
    #expect(throws: CocoaError.self) {
        try ExerciseMotion.decode(pack(stream, extra: articulated, prop: "slamBall", surface: "wall"))
    }
    let roll = try ExerciseMotion.decode(pack(stream, extra: articulated, prop: "rollingBall", surface: "mat"))
    #expect(roll["example"]?.prop == .rollingBall)
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, prop: "rollingBall", surface: "mat")) }
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, extra: articulated, prop: "rollingBall")) }
    #expect(throws: CocoaError.self) {
        try ExerciseMotion.decode(pack(stream, extra: articulated, prop: "rollingBall", surface: "mat", alternating: false))
    }
    let slice = (Data([0]) + pack(stream)).dropFirst()
    let motions = try ExerciseMotion.decode(slice)
    let example = try #require(motions["example"])
    let first = example.pose(at: 0.5)
    let other = example.pose(at: 0.5, mirrored: true)
    #expect(first.pelvis.x == 0.25)
    #expect(other.pelvis.x == -0.25)
    #expect(other.sides[0].hip == SIMD3(-0.5, 0.625, -0.25))
    #expect(other.sides[1].hip == SIMD3(0.25, 0.75, 0.125))
    #expect(other.sides[0].shoeAxis == SIMD3(0.875, -0.25, 0.375))
    #expect(example.camera(for: other, orbit: 0).target.x == 0.5)
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, version: 3)) }
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream, frames: 3)) }
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream.dropLast())) }
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(stream + [0])) }
    let zeroDistance = try #require(Data(base64Encoded:
        "eJxjYBgFJIED6AINDA4UGKcA1E88SACqxnAAEDgcsMMQ28dgz4ApShywB8J9JKm3Q1NvD3HXfgA9Sgnv"))
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(pack(zeroDistance)) }
}

private func legacyTriangle() -> (data: Data, firstBone: Int) {
    // One triangle from an older download. Legacy indices must remain in 0...22.
    var data = Data("WBAT".utf8)
    data += [UInt32(1), 3, 3].withUnsafeBytes { Data($0) }
    data += Data(repeating: 0, count: 3 * 52)
    let firstBone = data.count
    data += [UInt16(22), 0, 0, 0, 22, 0, 0, 0, 22, 0, 0, 0, 0, 1, 2].withUnsafeBytes { Data($0) }
    return (data, firstBone)
}

@Test func athleteMeshVersionBounds() throws {
    var (data, firstBone) = legacyTriangle()
    let legacy = try AthleteMesh(data: data)
    #expect(legacy.bones.first == 22)
    #expect(throws: CocoaError.self) { try ExerciseMotion.installed(ExerciseMotion.library, athlete: legacy) }
    data[firstBone] = UInt8(AthleteRig.bind.count - 1)
    #expect(throws: CocoaError.self) { try AthleteMesh(data: data) }
    data[4] = 2
    #expect(try AthleteMesh(data: data).bones.first == UInt8(AthleteRig.bind.count - 1))
    data[firstBone] = UInt8(AthleteRig.bind.count)
    #expect(throws: CocoaError.self) { try AthleteMesh(data: data) }
    data[firstBone] = 0
    data[4] = 3
    #expect(throws: CocoaError.self) { try AthleteMesh(data: data) }
}

@Test func externalPackIntegrity() throws {
    let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { do { try FileManager.default.removeItem(at: directory) } catch { Issue.record(error) } }
    let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appending(path: "../../Sources/WorkoutCore/Resources/MotionsPack.bin")
    let destination = directory.appending(path: "MotionsPack.bin")
    var data = try Data(contentsOf: source)
    try data.write(to: destination)
    let external = try ExerciseMotion.load(from: directory)
    #expect(Set(external.keys) == Set(ExerciseMotion.library.keys))
    data[data.count / 2] ^= 1
    try data.write(to: destination)
    #expect(throws: CocoaError.self) { try ExerciseMotion.load(from: directory) }
    #expect(throws: CocoaError.self) { try ExerciseMotion.decode(data.prefix(11)) }
    #expect(throws: CocoaError.self) { try AthleteMesh(data: data) }
}

@Test func authoredContacts() throws {
    let plank = try #require(ExerciseMotion.library["plank"])
    let bridge = try #require(ExerciseMotion.library["glute-bridge"])
    let burpee = try #require(ExerciseMotion.library["burpee"])
    let base = bridge.pose(at: 0)
    let hold = plank.pose(at: 0)
    let press = burpee.pose(at: 0.44)
    #expect(bridge.pose(at: 0.48).pelvis.y > base.pelvis.y + 0.25)
    #expect(press.chest.y < 0.13)
    #expect(burpee.pose(at: 0.84).sides.allSatisfy { $0.toe.y > 0.10 })
    for i in 0...240 {
        let time = Double(i)/240
        let lift = bridge.pose(at: time)
        let steady = plank.pose(at: time)
        #expect(lift.head == base.head)
        for j in 0...1 {
            #expect(lift.sides[j].ankle == base.sides[j].ankle)
            #expect(steady.sides[j].elbow == hold.sides[j].elbow && steady.sides[j].elbow.y < 0.05)
            if (0.2...0.63).contains(time) {
                #expect(burpee.pose(at: time).sides[j].wrist == press.sides[j].wrist)
            }
        }
    }
}
#endif

@Test func handWalkoutStartsInHighPlankAndReachesPastTheShoulders() throws {
    let motion = try #require(ExerciseMotion.library["hand-walkout"])
    let start = motion.pose(at: 0)
    let extended = motion.pose(at: 0.5)
    #expect(start.pelvis.y < 0.48)
    #expect(start.sides.allSatisfy { abs($0.shoulder.z - $0.wrist.z) < 0.04 && $0.wrist.y < 0.05 })
    #expect(extended.sides.allSatisfy { $0.wrist.z > $0.shoulder.z + 0.25 && $0.wrist.y < 0.05 })
    let poses = (0...240).map { motion.pose(at: Double($0) / 240) }
    #expect(poses.allSatisfy { abs($0.pelvis.y - start.pelvis.y) < 0.06 })
    #expect(poses.allSatisfy { $0.sides.contains { $0.wrist.y < 0.05 } })
    for index in 0...1 {
        #expect(poses.allSatisfy { simd_distance($0.sides[index].toe, start.sides[index].toe) < 0.006 })
        #expect(poses.prefix(120).contains { $0.sides[index].wrist.y > 0.08 })
        #expect(poses.suffix(120).contains { $0.sides[index].wrist.y > 0.08 })
        #expect(motion.pose(at: 1).sides[index].wrist == start.sides[index].wrist)
    }
}

@Test func inchwormWalkoutAlternatesSupportAndReturnsToStanding() throws {
    let motion = try #require(ExerciseMotion.library["inchworm-walkout"])
    let start = motion.pose(at: 0)
    let plank = motion.pose(at: 0.5)
    #expect(start.pelvis.y > 0.9 && plank.pelvis.y < 0.45)
    #expect(plank.sides.allSatisfy { $0.wrist.z > 1.3 && $0.wrist.y < 0.05 })
    #expect(plank.sides.allSatisfy { abs($0.wrist.z - $0.shoulder.z) < 0.05 })
    for i in 0...240 {
        let pose = motion.pose(at: Double(i) / 240)
        for j in 0...1 {
            #expect(simd_distance(pose.sides[j].toe, start.sides[j].toe) < 0.006)
        }
        if (48...192).contains(i) {
            #expect(pose.sides.contains { $0.wrist.y < 0.05 })
        }
    }
    #expect(motion.pose(at: 0.235).sides[0].wrist.y > 0.12)
    #expect(motion.pose(at: 0.305).sides[1].wrist.y > 0.12)
    #expect(motion.pose(at: 1).pelvis == start.pelvis)
}

@Test func kneesOpenWithThreeDifferentRangesOfMotion() throws {
    let clips = ExerciseMotion.library
    let seated = try #require(clips["butterfly-sit-up"])
    let short = try #require(clips["butterfly-crunch"])
    let tuck = try #require(clips["frog-crunch"])
    for motion in [seated, short, tuck] {
        for stop in motion.stops {
            let sides = motion.pose(at: stop).sides
            #expect(sides[1].knee.x - sides[0].knee.x > 0.55)
            #expect(simd_distance(sides[0].ankle, sides[1].ankle) < 0.20)
        }
    }
    let top = seated.pose(at: 0.5)
    #expect(seated.pose(at: 0).sides[0].wrist.z < -1)
    #expect(top.chest.z > top.pelvis.z)
    #expect(top.chest.y - top.pelvis.y > 0.48)
    #expect(top.sides[0].fingers.z > top.sides[0].ankle.z)
    #expect(short.pose(at: 0.5).chest.y < 0.26)
    #expect(tuck.pose(at: 0.5).sides[0].knee.z < tuck.pose(at: 0).sides[0].knee.z - 0.25)
}

@Test func floorExercisesKeepTheirDistinctPatterns() throws {
    let clips = ExerciseMotion.library
    let curl = try #require(clips["crunch"])
    let reverse = try #require(clips["reverse-crunch"])
    let hold = try #require(clips["crunch-hold"])
    let shoulders = curl.pose(at: 0.5)
    let hips = reverse.pose(at: 0.5)
    #expect(shoulders.chest.y - shoulders.pelvis.y > 0.10)
    #expect(hips.pelvis.y - hips.chest.y > 0.10)
    #expect(hold.pose(at: 0.25).chest == hold.pose(at: 0.75).chest)
    #expect(hold.pose(at: 0.5).chest.y > hold.pose(at: 0).chest.y + 0.09)

    let single = try #require(clips["single-leg-raise"])
    let pair = try #require(clips["double-leg-raise"])
    let top = single.pose(at: 0).sides
    for index in 0...1 {
        let bottom = single.pose(at: 0.54, mirrored: index == 0).sides
        #expect(bottom[1 - index].ankle == top[1 - index].ankle)
        #expect(bottom[index].ankle.y < top[index].ankle.y - 0.6)
        #expect(pair.pose(at: 0.54).sides[index].ankle.y < 0.35)
    }
    let kicks = try #require(clips["flutter-kick"])
    let scissors = try #require(clips["scissor-kick"])
    let short = kicks.pose(at: 0).sides
    let long = scissors.pose(at: 0).sides
    #expect(kicks.duration < scissors.duration)
    #expect((0.15...0.30).contains(short[0].ankle.y - short[1].ankle.y))
    #expect(long[0].ankle.y - long[1].ankle.y > 0.65)
}

@Test func floorPressesPivotAboutPlantedFeet() throws {
    let pike = try #require(ExerciseMotion.library["pike-push-up"])
    let top = pike.pose(at: 0)
    let low = pike.pose(at: pike.stops[2])
    #expect(low.head.y < 0.18 && low.pelvis.y > low.chest.y + 0.30)
    #expect(low.head.z > top.head.z + 0.20)
    #expect(low.sides.allSatisfy { abs($0.elbow.x - $0.wrist.x) < 0.10 })

    for name in ["push-up", "hand-release-push-up", "renegade-row", "triceps-push-up"] {
        let motion = try #require(ExerciseMotion.library[name])
        let start = motion.pose(at: 0)
        for step in 0...60 {
            let pose = motion.pose(at: Double(step) / 60)
            for (side, initial) in zip(pose.sides, start.sides) {
                #expect(side.toe == initial.toe)
                #expect(simd_distance(side.hip, side.ankle) > 0.858)
            }
        }
    }
    let row = try #require(ExerciseMotion.library["renegade-row"])
    let brace = row.pose(at: 0)
    #expect(brace.sides[1].toe.x - brace.sides[0].toe.x > 0.40)
    #expect(brace.sides.map(\.gripAxis) == row.pose(at: 1, mirrored: true).sides.map(\.gripAxis))
}
