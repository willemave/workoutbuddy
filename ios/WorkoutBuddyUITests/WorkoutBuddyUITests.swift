import XCTest

@MainActor final class WorkoutBuddyUITests: XCTestCase {
    /// These tests find controls by their English labels and assert kilograms, so they always run in English with kg
    /// whatever the simulator's language and region.
    private static let english = ["-AppleLanguages", "(en)", "-AppleLocale", "en_US", "-weightUnit", "kg"]

    private func assertNoIllustrations(_ app: XCUIApplication, file: StaticString = #filePath, line: UInt = #line) {
        let illustration = NSPredicate(format: "label BEGINSWITH %@", "Illustration demonstrating ")
        XCTAssertFalse(app.descendants(matching: .any).matching(illustration).firstMatch.exists, file: file, line: line)
    }

    /// `spoken` holds what the scripted microphone hears, one phrase per take.
    private func launch(reset: Bool, spoken: [String] = []) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = Self.english + (reset ? ["--uitesting", "--reset-test-state"] : ["--uitesting"])
        if !spoken.isEmpty { app.launchArguments += ["--spoken", spoken.joined(separator: "|")] }
        app.launch()
        return app
    }

    /// First run: gear → athlete → week (Strength preset) → today.
    private func completeSetup(_ app: XCUIApplication, adding gear: [String] = [], avatar: String? = nil) {
        let start = app.buttons["welcomeStart"]
        XCTAssertTrue(start.waitForExistence(timeout: 15))
        start.tap()                                  // 01 welcome
        let next = app.buttons["onboardingNext"]
        XCTAssertTrue(next.waitForExistence(timeout: 15))
        // The launch animation can still move a hittable control above the tap location.
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 5))
        XCTAssertTrue(app.windows.firstMatch.wait(for: \.frame.origin, toEqual: .zero, timeout: 5))
        XCTAssertTrue(next.wait(for: \.isHittable, toEqual: true, timeout: 5))
        for item in gear {
            let option = app.buttons["\(item), don't have"]
            XCTAssertTrue(option.wait(for: \.isHittable, toEqual: true, timeout: 5))
            option.tap()
            XCTAssertTrue(app.buttons["\(item), have"].waitForExistence(timeout: 5))
        }
        next.tap()                                   // 02 gear → 03 athlete
        let femaleButton = app.buttons["athlete-female"]
        XCTAssertTrue(femaleButton.waitForExistence(timeout: 5), "Athlete step should follow Gear")
        if let avatar {
            let choice = app.buttons["athlete-\(avatar)"]
            XCTAssertTrue(choice.waitForExistence(timeout: 5))
            choice.tap()
            XCTAssertTrue(choice.isSelected)
        }
        let athleteNext = app.buttons["onboardingNext"]
        XCTAssertTrue(athleteNext.waitForExistence(timeout: 5))
        athleteNext.tap()                            // 03 athlete → 04 week
        let monday = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Monday")).firstMatch
        XCTAssertTrue(monday.waitForExistence(timeout: 5), "Week step should show day rows")
        let finish = app.buttons["finishSetup"]
        XCTAssertTrue(finish.waitForExistence(timeout: 5))
        finish.tap()                                 // 04 week → today
        XCTAssertTrue(app.buttons["openSettings"].waitForExistence(timeout: 10))
    }

    private func buildAndStart(_ app: XCUIApplication, day: String? = nil) {
        if let day { app.buttons.matching(NSPredicate(format: "label CONTAINS %@", day)).firstMatch.tap() }
        // Workouts for the week build automatically; there is no build button.
        XCTAssertFalse(app.buttons["generateWorkout"].exists)
        let start = app.buttons["startWorkout"]
        XCTAssertTrue(start.waitForExistence(timeout: 15))
        start.tap()
    }

    private func saveLog(_ app: XCUIApplication) {
        let save = app.buttons["saveWorkoutLog"]
        XCTAssertTrue(save.waitForExistence(timeout: 5))
        save.tap()
        if app.alerts.firstMatch.waitForExistence(timeout: 2) {
            XCTFail(app.alerts.firstMatch.debugDescription)
        }
        XCTAssertTrue(app.staticTexts["sessionLogged"].waitForExistence(timeout: 10))
    }

    /// Taps the mic and waits for the take to end after its pause.
    private func speak(_ app: XCUIApplication, into field: String, file: StaticString = #filePath, line: UInt = #line) {
        let mic = app.buttons["\(field)-mic"]
        XCTAssertTrue(mic.waitForExistence(timeout: 5), file: file, line: line)
        let idle = mic.label
        mic.tap()
        XCTAssertTrue(mic.wait(for: \.label, toEqual: "Stop listening", timeout: 3), file: file, line: line)
        capture(app, "Listening-\(field)")
        XCTAssertTrue(mic.wait(for: \.label, toEqual: idle, timeout: 10), file: file, line: line)
        XCTAssertFalse(app.keyboards.firstMatch.exists, file: file, line: line)
    }

    private func capture(_ app: XCUIApplication, _ name: String) {
        let image = XCTAttachment(screenshot: app.screenshot())
        image.name = name
        image.lifetime = .keepAlways
        add(image)
    }

    private func skipWarmup(_ app: XCUIApplication) {
        let skip = app.buttons["skipWarmup"]
        XCTAssertTrue(skip.waitForExistence(timeout: 5))
        skip.tap()
        XCTAssertTrue(skip.waitForNonExistence(timeout: 5))
    }

    func testCustomizeDayAndResumeStrength() {
        let app = launch(reset: true)
        completeSetup(app)
        let optionsButton = app.buttons["dayOptions"]
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 20))
        XCTAssertGreaterThanOrEqual(optionsButton.frame.height, 43.9)
        let summary = app.staticTexts["daySummary"]
        XCTAssertTrue(summary.waitForExistence(timeout: 5))
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("35 min"), summary.label)
        XCTAssertEqual(optionsButton.value as? String, "35 minutes, warm-up Standard")
        let first = app.buttons["weeklyRoutineTitle"].label
        let steps = app.buttons["warmupSteps"]
        XCTAssertTrue(steps.waitForExistence(timeout: 5))
        XCTAssertFalse(optionsButton.frame.intersects(steps.frame), "Options \(optionsButton.frame) should not overlap warm-up row \(steps.frame)")
        capture(app, "Today")
        // Expand warm-up, then turn Warm-up OFF via Options -> Warm-up submenu and verify it collapses.
        steps.tap()
        XCTAssertTrue(app.buttons["warmupStep-1"].waitForExistence(timeout: 5))
        optionsButton.tap()
        let warmupMenu = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Warm-up")).firstMatch
        XCTAssertTrue(warmupMenu.waitForExistence(timeout: 5))
        warmupMenu.tap()
        let offOption = app.buttons["Off"]
        XCTAssertTrue(offOption.waitForExistence(timeout: 5))
        offOption.tap()
        XCTAssertTrue(steps.waitForNonExistence(timeout: 5))
        XCTAssertEqual(first, app.buttons["weeklyRoutineTitle"].label)
        XCTAssertEqual(optionsButton.value as? String, "30 minutes, warm-up Off")
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("30 min"), summary.label)
        capture(app, "WarmupOff")
        optionsButton.tap()
        XCTAssertTrue(warmupMenu.waitForExistence(timeout: 5))
        warmupMenu.tap()
        let standardOption = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Standard")).firstMatch
        XCTAssertTrue(standardOption.waitForExistence(timeout: 5))
        standardOption.tap()
        XCTAssertTrue(steps.waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["warmupStep-1"].exists, "Re-enabling warm-up should start collapsed")
        XCTAssertEqual(optionsButton.value as? String, "35 minutes, warm-up Standard")
        steps.tap()
        let walk = app.buttons["warmupStep-1"]
        XCTAssertTrue(walk.waitForExistence(timeout: 5))
        XCTAssertTrue(walk.label.localizedCaseInsensitiveContains("Hand Walkout"), walk.label)
        walk.tap()
        let stage = app.buttons["motionStage"]
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Hand Walkout"))
        capture(app, "Walkout")
        walk.tap()
        app.swipeDown()
        steps.tap()
        XCTAssertEqual(optionsButton.value as? String, "35 minutes, warm-up Standard")
        XCTAssertFalse(app.buttons["planRow-4"].exists)
        optionsButton.tap()
        let option50 = app.buttons["50 min"]
        XCTAssertTrue(option50.waitForExistence(timeout: 5))
        option50.tap()
        XCTAssertTrue(app.buttons["planRow-4"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["planRow-5"].exists)
        XCTAssertEqual(optionsButton.value as? String, "50 minutes, warm-up Standard")
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("50 min"), summary.label)
        app.swipeUp()
        XCTAssertTrue(app.buttons["planRow-4"].isHittable)
        capture(app, "Strength45")
        // Verify New Workout preserves the 50 min + warm-up setting, shows Undo inline with zero shift, and Undo restores the exact previous draft.
        app.swipeDown()
        let beforeRebuild = [app.buttons["weeklyRoutineTitle"].label, app.buttons["planRow-1"].label]
        let optionsYBeforeRebuild = optionsButton.frame.minY
        let warmupYBeforeRebuild = steps.frame.minY
        optionsButton.tap()
        let newWorkoutItem = app.buttons["New workout"]
        XCTAssertTrue(newWorkoutItem.waitForExistence(timeout: 5))
        newWorkoutItem.tap()
        let undoRebuild = app.buttons["undoWorkoutRebuild"]
        XCTAssertTrue(undoRebuild.waitForExistence(timeout: 15))
        XCTAssertGreaterThanOrEqual(undoRebuild.frame.height, 43.9)
        XCTAssertEqual(undoRebuild.frame.minY, optionsYBeforeRebuild, accuracy: 1.0)
        XCTAssertEqual(optionsButton.frame.minY, optionsYBeforeRebuild, accuracy: 1.0)
        XCTAssertEqual(steps.frame.minY, warmupYBeforeRebuild, accuracy: 1.0)
        XCTAssertFalse(optionsButton.frame.intersects(undoRebuild.frame), "Options \(optionsButton.frame) should not overlap Undo \(undoRebuild.frame)")
        XCTAssertFalse(undoRebuild.frame.intersects(steps.frame), "Undo \(undoRebuild.frame) should not overlap warm-up row \(steps.frame)")
        XCTAssertEqual(optionsButton.value as? String, "50 minutes, warm-up Standard")
        let afterRebuild = [app.buttons["weeklyRoutineTitle"].label, app.buttons["planRow-1"].label]
        XCTAssertNotEqual(afterRebuild, beforeRebuild, "New workout should replace the routine before Undo")
        capture(app, "UndoBanner")
        undoRebuild.tap()
        XCTAssertTrue(undoRebuild.waitForNonExistence(timeout: 5))
        XCTAssertEqual(steps.frame.minY, warmupYBeforeRebuild, accuracy: 1.0)
        XCTAssertEqual([app.buttons["weeklyRoutineTitle"].label, app.buttons["planRow-1"].label], beforeRebuild)
        buildAndStart(app)
        XCTAssertTrue(app.staticTexts["warmupExercise"].waitForExistence(timeout: 5))
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        capture(app, "StrengthWarmup")
        app.buttons["pauseTimer"].tap()
        XCTAssertTrue(app.buttons["resumeTimer"].waitForExistence(timeout: 5))
        app.buttons["Skip to next interval"].tap()
        expectation(for: NSPredicate(format: "label CONTAINS[c] 'Hand Walkout'"), evaluatedWith: stage)
        waitForExpectations(timeout: 5)
        skipWarmup(app)
        XCTAssertTrue(app.buttons["logSet"].waitForExistence(timeout: 5))
        app.terminate()
        let resumed = launch(reset: false)
        XCTAssertTrue(resumed.buttons["startWorkout"].waitForExistence(timeout: 15))
        // Started day keeps Options enabled for Warm-up only, while Length & New workout are disabled inside.
        let resumedOptions = resumed.buttons["dayOptions"]
        XCTAssertTrue(resumedOptions.exists)
        XCTAssertTrue(resumedOptions.isEnabled)
        resumedOptions.tap()
        XCTAssertTrue(resumed.buttons["New workout"].waitForExistence(timeout: 5))
        XCTAssertFalse(resumed.buttons["New workout"].isEnabled)
        XCTAssertTrue(resumed.buttons["Warm-up only"].isEnabled)
        resumed.coordinate(withNormalizedOffset: CGVector(dx: 0.1, dy: 0.9)).tap()
        buildAndStart(resumed)
        XCTAssertTrue(resumed.buttons["logSet"].waitForExistence(timeout: 5))
        XCTAssertFalse(resumed.buttons["skipWarmup"].exists)
    }

    func testStartedDayStandaloneWarmupUsesCurrentRestrictions() throws {
        let app = launch(reset: true)
        completeSetup(app)
        buildAndStart(app)
        skipWarmup(app)
        XCTAssertTrue(app.buttons["logSet"].waitForExistence(timeout: 5))
        app.terminate()

        let resumed = launch(reset: false)
        XCTAssertTrue(resumed.buttons["startWorkout"].waitForExistence(timeout: 15))
        resumed.buttons["openSettings"].tap()
        let noFloor = resumed.switches["No floor work"]
        for _ in 0..<3 where !noFloor.exists || !noFloor.isHittable { resumed.swipeUp() }
        XCTAssertTrue(noFloor.isHittable)
        // Tap the switch control itself; on iPad the row is wide and a tap on the label does not toggle.
        noFloor.switches.firstMatch.tap()
        expectation(for: NSPredicate(format: "value == '1'"), evaluatedWith: noFloor)
        waitForExpectations(timeout: 5)
        resumed.buttons["BackButton"].firstMatch.tap()
        let menu = resumed.buttons["dayOptions"]
        XCTAssertTrue(menu.waitForExistence(timeout: 5))
        menu.tap()
        XCTAssertTrue(resumed.buttons["Warm-up only"].waitForExistence(timeout: 5))
        XCTAssertFalse(resumed.buttons["New workout"].isEnabled)
        resumed.buttons["Warm-up only"].tap()
        let title = resumed.staticTexts["warmupExercise"]
        XCTAssertTrue(title.waitForExistence(timeout: 5))
        let first = title.label
        resumed.buttons["skipStandaloneWarmup"].tap()
        expectation(for: NSPredicate(format: "label != %@", first), evaluatedWith: title)
        waitForExpectations(timeout: 5)
        XCTAssertEqual(title.label.uppercased(), "STANDING ELBOW TO KNEE")
        resumed.buttons["endStandaloneWarmup"].tap()
        buildAndStart(resumed)
        XCTAssertTrue(resumed.buttons["logSet"].waitForExistence(timeout: 5))
    }

    func testSetupGenerateAndLog() throws {
        let app = launch(reset: true)
        completeSetup(app)
        buildAndStart(app)                           // Saturday is a strength day in the Strength preset
        skipWarmup(app)
        let logSet = app.buttons["logSet"]
        XCTAssertTrue(logSet.waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["Increase kg"].exists, "Bodyweight moves should hide the weight column")
        logSet.tap()
        app.buttons["endWorkout"].tap()
        saveLog(app)
        app.terminate()
        let relaunched = launch(reset: false, spoken: ["squat"])
        XCTAssertTrue(relaunched.staticTexts["sessionLogged"].waitForExistence(timeout: 10))
        XCTAssertFalse(relaunched.buttons["onboardingNext"].exists, "Setup must only run once")
        relaunched.buttons["openLibrary"].tap()
        speak(relaunched, into: "librarySearch")
        let kettlebellSquat = relaunched.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Kettlebell Squat")).firstMatch
        XCTAssertTrue(kettlebellSquat.waitForExistence(timeout: 10))
        kettlebellSquat.tap()
        XCTAssertTrue(relaunched.buttons["motionStage"].waitForExistence(timeout: 5))
        XCTAssertTrue(relaunched.descendants(matching: .any)["motionScrubber"].exists)
        assertNoIllustrations(relaunched)
    }

    func testSpokenNotesAndPreference() {
        let app = launch(reset: true, spoken: ["Quiet HIIT", "Felt strong", "Knees were fine"])
        completeSetup(app)

        let settings = app.buttons["openSettings"]
        XCTAssertTrue(settings.waitForExistence(timeout: 10))
        settings.tap()
        let preferenceMic = app.buttons["settingsTrainingPreferences-mic"]
        for _ in 0..<5 where !preferenceMic.exists || !preferenceMic.isHittable { app.swipeUp() }
        speak(app, into: "settingsTrainingPreferences")
        capture(app, "PreferenceVoice")
        app.buttons["BackButton"].firstMatch.tap()
        XCTAssertTrue(app.buttons["rebuildWeek"].waitForExistence(timeout: 10))
        app.buttons["rebuildWeek"].tap()
        XCTAssertTrue(app.staticTexts["Standing preference: Quiet HIIT"].waitForExistence(timeout: 5))
        app.buttons["Close"].tap()

        buildAndStart(app)
        skipWarmup(app)
        let logSet = app.buttons["logSet"]
        XCTAssertTrue(logSet.waitForExistence(timeout: 5))
        logSet.tap()
        app.buttons["endWorkout"].tap()
        let noteMic = app.buttons["workoutNote-mic"]
        XCTAssertTrue(app.buttons["saveWorkoutLog"].waitForExistence(timeout: 5))
        for _ in 0..<4 where !noteMic.exists || !noteMic.isHittable { app.swipeUp() }
        speak(app, into: "workoutNote")
        capture(app, "NoteVoice")
        // Saving while the microphone is still on keeps the words heard so far.
        noteMic.tap()
        XCTAssertTrue(app.staticTexts["Felt strong Knees were fine"].waitForExistence(timeout: 5))
        saveLog(app)
        app.buttons["viewJournalEntry"].tap()
        let saved = app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "Felt strong Knees were fine")).firstMatch
        XCTAssertTrue(saved.waitForExistence(timeout: 5))
    }

    func testStrengthNote() {
        let app = launch(reset: true, spoken: ["Make strength harder"])
        completeSetup(app)
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 20))
        app.buttons["rebuildWeek"].tap()
        let note = app.descendants(matching: .any)["rebuildWeekNote"].firstMatch
        XCTAssertTrue(note.waitForExistence(timeout: 5))
        capture(app, "StrengthNote")
        speak(app, into: "rebuildWeekNote")
        XCTAssertEqual(note.label, "Make strength harder")
        capture(app, "StrengthNoteSpoken")
        app.buttons["confirmRebuildWeek"].tap()
        let increased = app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "15 sets")).firstMatch
        XCTAssertTrue(increased.waitForExistence(timeout: 15))
    }

    func testWeeklyPlannerRunsAfterSetupAndSurvivesRelaunch() throws {
        let app = launch(reset: true)
        completeSetup(app)
        let title = app.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(title.waitForExistence(timeout: 30))
        let originalTitle = title.label
        XCTAssertTrue(app.buttons["startWorkout"].exists)
        title.tap()
        let details = app.buttons["inlineDetails"]
        XCTAssertTrue(details.waitForExistence(timeout: 5))
        details.tap()
        let detailTitle = app.staticTexts["exerciseDetailTitle"]
        XCTAssertTrue(detailTitle.waitForExistence(timeout: 5))
        let originalExerciseName = detailTitle.label
        XCTAssertTrue(originalTitle.localizedCaseInsensitiveContains(originalExerciseName),
                      "Expected detail title '\(originalExerciseName)' to match row '\(originalTitle)'")
        let swapButton = app.buttons["swapSingleExercise"]
        XCTAssertTrue(swapButton.waitForExistence(timeout: 5))
        swapButton.tap()
        let swapped = NSPredicate(format: "label != %@", originalExerciseName)
        expectation(for: swapped, evaluatedWith: detailTitle)
        waitForExpectations(timeout: 5)
        let undoButton = app.buttons["undoExerciseSwap"]
        XCTAssertTrue(undoButton.waitForExistence(timeout: 5))
        undoButton.tap()
        let restored = NSPredicate(format: "label == %@", originalExerciseName)
        expectation(for: restored, evaluatedWith: detailTitle)
        waitForExpectations(timeout: 5)
        swapButton.tap()
        expectation(for: swapped, evaluatedWith: detailTitle)
        waitForExpectations(timeout: 5)
        let swappedExerciseName = detailTitle.label
        let demo = app.buttons["motionStage"]
        XCTAssertTrue(demo.waitForExistence(timeout: 5))
        XCTAssertTrue(demo.label.localizedCaseInsensitiveContains(swappedExerciseName), demo.label)
        let back = app.buttons["detailBack"]
        XCTAssertTrue(back.waitForExistence(timeout: 5))
        back.tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 5))
        let updatedTitle = app.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(updatedTitle.waitForExistence(timeout: 5))
        let updatedLabel = updatedTitle.label
        XCTAssertTrue(updatedLabel.localizedCaseInsensitiveContains(swappedExerciseName),
                      "Expected updated Today row '\(updatedLabel)' to show swapped exercise '\(swappedExerciseName)'")
        app.terminate()
        let relaunched = launch(reset: false)
        let saved = relaunched.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(saved.waitForExistence(timeout: 15))
        XCTAssertEqual(saved.label, updatedLabel)
        XCTAssertTrue(relaunched.buttons["startWorkout"].exists)
    }

    func testSettingsReopensGearAndWeek() throws {
        let app = launch(reset: true)
        completeSetup(app)
        app.buttons["openSettings"].tap()
        let standardWarmup = app.buttons["settingsWarmup-standard"]
        XCTAssertTrue(standardWarmup.waitForExistence(timeout: 5))
        XCTAssertTrue(standardWarmup.isSelected)
        let backReset = app.buttons["settingsWarmup-backFriendly"]
        XCTAssertTrue(backReset.exists)
        backReset.tap()
        XCTAssertTrue(backReset.isSelected)
        let offWarmup = app.buttons["settingsWarmup-off"]
        offWarmup.tap()
        XCTAssertTrue(offWarmup.isSelected)
        app.swipeUp()
        XCTAssertTrue(app.buttons["checkContent"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["exportFeedback"].exists)
        let shot = XCTAttachment(screenshot: app.screenshot())
        shot.name = "ContentSettings"
        shot.lifetime = .keepAlways
        add(shot)
        app.buttons["exportFeedback"].tap()
        XCTAssertTrue(app.buttons["Share feedback.json"].waitForExistence(timeout: 5))
        app.swipeDown()
        let settingsGear = app.buttons["settingsGear"]
        XCTAssertTrue(settingsGear.waitForExistence(timeout: 5))
        settingsGear.tap()
        XCTAssertTrue(app.buttons["onboardingNext"].waitForExistence(timeout: 5))
        app.buttons["onboardingNext"].tap()          // Save
        XCTAssertTrue(app.buttons["settingsWeek"].waitForExistence(timeout: 5))
        app.buttons["settingsWeek"].tap()
        let monday = app.descendants(matching: .any).matching(identifier: "minutes-Mon").firstMatch
        XCTAssertTrue(monday.waitForExistence(timeout: 5))
        monday.tap()                                 // 30 → 40 (Strength preset: 180 min over 6 days)
        XCTAssertEqual(monday.value as? String, "40 minutes")
        let from = monday.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
        from.press(forDuration: 0.5, thenDragTo: from.withOffset(CGVector(dx: 0, dy: -60)))   // hold, drag up ≈ +6
        let value = (monday.value as? String) ?? ""
        XCTAssertTrue(value.hasSuffix("minutes") && value != "40 minutes", "Hold and drag should change by single minutes, got \(value)")
    }

    func testHIITTimerSurvivesRelaunch() throws {
        let app = launch(reset: true)
        completeSetup(app)
        buildAndStart(app, day: "Tuesday")           // HIIT in the Strength preset
        XCTAssertTrue(app.buttons["pauseTimer"].waitForExistence(timeout: 5), "Start should start the timer")
        XCTAssertTrue(app.staticTexts["timerCountdown"].exists)
        app.terminate()
        let relaunched = launch(reset: false)
        XCTAssertTrue(relaunched.buttons["openSettings"].waitForExistence(timeout: 10))
        relaunched.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Tuesday")).firstMatch.tap()
        relaunched.buttons["startWorkout"].tap()
        XCTAssertTrue(relaunched.buttons["pauseTimer"].waitForExistence(timeout: 5))
        relaunched.buttons["pauseTimer"].tap()
        XCTAssertTrue(relaunched.buttons["resumeTimer"].waitForExistence(timeout: 5))
        XCTAssertEqual(relaunched.staticTexts["timerPhaseTitle"].label, "Paused")
        // Resuming and explicitly closing via X must pause and persist the timer instead of ticking silently.
        relaunched.buttons["resumeTimer"].tap()
        XCTAssertTrue(relaunched.buttons["pauseTimer"].waitForExistence(timeout: 5))
        let close = relaunched.buttons["Close timer"]
        XCTAssertTrue(close.waitForExistence(timeout: 5))
        close.tap()
        XCTAssertTrue(relaunched.buttons["startWorkout"].waitForExistence(timeout: 5))
        relaunched.buttons["startWorkout"].tap()
        XCTAssertTrue(relaunched.buttons["resumeTimer"].waitForExistence(timeout: 5))
        XCTAssertEqual(relaunched.staticTexts["timerPhaseTitle"].label, "Paused")
    }

    func testAccessibleTimerAndJournalControls() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "-UIPreferredContentSizeCategoryName",
                               "UICTContentSizeCategoryAccessibilityXXXL"]
        app.launch()
        completeSetup(app)
        let optionsButton = app.buttons["dayOptions"]
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 15))
        XCTAssertEqual(optionsButton.value as? String, "35 minutes, warm-up Standard")
        XCTAssertTrue(optionsButton.isHittable, "Options should be hittable at AccessibilityXXXL")
        XCTAssertTrue(app.frame.contains(optionsButton.frame), "Options clipped at AccessibilityXXXL: \(optionsButton.frame) outside \(app.frame)")
        XCTAssertGreaterThanOrEqual(optionsButton.frame.height, 43.9)
        let summary = app.staticTexts["daySummary"]
        XCTAssertTrue(summary.waitForExistence(timeout: 5))
        XCTAssertFalse(summary.frame.intersects(optionsButton.frame), "Summary \(summary.frame) and Options \(optionsButton.frame) should not collide at AccessibilityXXXL")
        capture(app, "LargeLength")
        buildAndStart(app, day: "Tuesday")
        let pause = app.buttons["pauseTimer"]
        XCTAssertTrue(pause.waitForExistence(timeout: 5))
        for control in [pause, app.buttons["Skip to next interval"], app.buttons["skipWarmup"]] {
            XCTAssertTrue(control.isHittable)
            XCTAssertTrue(app.frame.contains(control.frame))
            XCTAssertGreaterThanOrEqual(control.frame.height, 44)
        }
        skipWarmup(app)
        XCTAssertGreaterThanOrEqual(app.buttons["endWorkout"].frame.height, 44)
        pause.tap()
        app.buttons["endWorkout"].tap()

        XCTAssertTrue(app.staticTexts["minutes 1"].waitForExistence(timeout: 5))
        let effort = app.buttons["Effort 10"]
        func reveal(_ button: XCUIElement) {
            let scroll = app.scrollViews.firstMatch
            for _ in 0..<24 {
                if button.exists && scroll.frame.contains(button.frame) && button.isHittable { return }
                // Hold at the end of the drag so the large-text list settles before the next tap.
                let from = scroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.8))
                let to = scroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.25))
                from.press(forDuration: 0.1, thenDragTo: to, withVelocity: .slow, thenHoldForDuration: 0.25)
            }
            XCTFail("Could not reveal \(button)")
        }
        reveal(effort)
        XCTAssertGreaterThanOrEqual(effort.frame.height, 44)
        effort.tap()
        XCTAssertTrue(effort.isSelected)
        saveLog(app)
        let entry = app.buttons["viewJournalEntry"]
        reveal(entry)
        entry.tap()
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "effort 10/10"))
            .firstMatch.waitForExistence(timeout: 5))
    }

    func testStrengthHasSetsAndNoTimer() throws {
        let app = launch(reset: true)
        completeSetup(app, adding: ["Dumbbell"])
        buildAndStart(app, day: "Monday")
        skipWarmup(app)
        XCTAssertTrue(app.buttons["logSet"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["timerCountdown"].exists)
        for _ in 0..<8 where !app.buttons["Increase kg"].exists && app.buttons["skipMove"].exists {
            app.buttons["skipMove"].tap()
        }
        XCTAssertTrue(app.buttons["Increase kg"].exists, "Weighted gear should produce at least one weighted strength move")
        for _ in 0..<2 { app.buttons["Increase reps"].tap() }     // 10 → 12
        for _ in 0..<7 { app.buttons["Increase kg"].tap() }       // 0 → 17.5
        app.buttons["logSet"].tap()
        app.buttons["endWorkout"].tap()
        saveLog(app)
        app.buttons["viewJournalEntry"].tap()
        XCTAssertTrue(app.staticTexts["12 reps × 17.5 kg"].waitForExistence(timeout: 5))
    }

    func testDemoListsTheEquipmentItShows() throws {
        let app = launch(reset: true, spoken: ["Show me rowing.", "rower"])
        completeSetup(app)
        app.buttons["openLibrary"].tap()
        speak(app, into: "librarySearch")
        let rowing = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Rowing,")).firstMatch
        XCTAssertTrue(rowing.waitForExistence(timeout: 5))
        capture(app, "RowingEquipment")
        XCTAssertEqual(rowing.label, "Rowing, Rower")
        app.buttons["librarySearch-clear"].tap()
        speak(app, into: "librarySearch")
        let match = try XCTUnwrap(rowing.waitForExistence(timeout: 5) ? rowing : nil)
        match.tap()
        XCTAssertTrue(app.buttons["motionStage"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label =[c] %@", "Rower")).firstMatch.exists)
        capture(app, "RowerDetail")
    }

    func testLibraryShowsInstalledDemos() {
        let app = launch(reset: true, spoken: ["dead bug", "workout instruction"])
        completeSetup(app)
        app.buttons["openLibrary"].tap()
        speak(app, into: "librarySearch")
        let standard = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Dead Bug,")).firstMatch
        XCTAssertTrue(standard.waitForExistence(timeout: 5))
        XCTAssertEqual(standard.value as? String, "3D demo")
        XCTAssertTrue(app.staticTexts["libraryDemoCount"].exists)
        XCTAssertTrue(standard.isHittable)
        capture(app, "LibraryDemos")
        standard.tap()
        let stage = app.buttons["motionStage"]
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Dead Bug"), stage.label)
        capture(app, "LibraryDemoDetail")
        app.buttons["detailBack"].tap()
        app.buttons["librarySearch-clear"].tap()
        speak(app, into: "librarySearch")
        let match = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Staggered Romanian Deadlift,")).firstMatch
        XCTAssertTrue(match.waitForExistence(timeout: 5))
        XCTAssertEqual(match.value as? String, "3D demo")
        XCTAssertFalse(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Workout Instruction,")).firstMatch.exists)
        capture(app, "LibraryFiltered")
    }

    func testLibraryKeyboardSearch() {
        let app = launch(reset: true, spoken: ["dead bug"])
        completeSetup(app)
        app.buttons["openLibrary"].tap()

        let field = app.textFields["librarySearch"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        capture(app, "LibraryKeyboardIdle")

        field.tap()
        field.typeText("kettlebell swing")
        let swing = app.buttons["libraryResult-kettlebell-swing"]
        XCTAssertTrue(swing.waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Dead Bug,")).firstMatch.exists)
        capture(app, "LibraryKeyboardFiltered")

        let clear = app.buttons["librarySearch-clear"]
        XCTAssertTrue(clear.waitForExistence(timeout: 5))
        clear.tap()
        XCTAssertTrue(clear.waitForNonExistence(timeout: 5))
        let anyResult = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH %@", "libraryResult-")).firstMatch
        XCTAssertTrue(anyResult.waitForExistence(timeout: 5))

        field.typeText("zzzznotamovement\n")
        XCTAssertTrue(app.staticTexts["NO MATCHES"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.keyboards.firstMatch.exists)
        capture(app, "LibraryKeyboardNoMatches")

        clear.tap()
        field.tap()
        speak(app, into: "librarySearch")
        let deadBug = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Dead Bug,")).firstMatch
        XCTAssertTrue(deadBug.waitForExistence(timeout: 5))
        deadBug.tap()
        XCTAssertTrue(app.buttons["motionStage"].waitForExistence(timeout: 5))
        app.buttons["detailBack"].tap()
        XCTAssertTrue(deadBug.waitForExistence(timeout: 5))
        XCTAssertFalse(app.keyboards.firstMatch.exists)
    }

    func testDuoGutterListLayout() {
        let app = launch(reset: true)
        let start = app.buttons["welcomeStart"]
        XCTAssertTrue(start.waitForExistence(timeout: 15))
        start.tap()

        let dumbbell = app.buttons["Dumbbell, don't have"]
        XCTAssertTrue(dumbbell.waitForExistence(timeout: 15))
        capture(app, "GutterGear")
        let window = app.windows.firstMatch.frame
        let isDuoCover = window.width > 440 && window.width < 500 && window.height < 700
        if isDuoCover {
            // Verify real hit-testing inside the 84 pt trailing gutter (the trailing status chip).
            XCTAssertGreaterThan(dumbbell.frame.maxX, window.width - 30,
                                 "Gear rows should extend into Duo's trailing gutter")
            dumbbell.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
            XCTAssertTrue(app.buttons["Dumbbell, have"].waitForExistence(timeout: 5),
                          "Tapping inside Duo's trailing gutter must register")
        } else {
            dumbbell.tap()
        }
        app.buttons["onboardingNext"].tap()
        XCTAssertTrue(app.buttons["athlete-female"].waitForExistence(timeout: 5))
        app.buttons["onboardingNext"].tap()
        let finish = app.buttons["finishSetup"]
        XCTAssertTrue(finish.waitForExistence(timeout: 5))
        finish.tap()

        let settings = app.buttons["openSettings"]
        let row = app.buttons["weeklyRoutineTitle"]
        let startWorkout = app.buttons["startWorkout"]
        XCTAssertTrue(settings.waitForExistence(timeout: 10))
        XCTAssertTrue(row.waitForExistence(timeout: 15))
        XCTAssertTrue(startWorkout.waitForExistence(timeout: 5))
        capture(app, "GutterToday")

        if isDuoCover {
            XCTAssertGreaterThan(row.frame.maxX, settings.frame.maxX + 40,
                                 "Today list rows should extend into Duo's trailing gutter while header stays clear")
            XCTAssertGreaterThan(startWorkout.frame.maxX, settings.frame.maxX + 40,
                                 "Today CTA should align with full-width Duo list rows")
            // Verify the whole screen (header + list) scrolls together on Duo cover.
            let initialSettingsY = settings.frame.minY
            let scroll = app.scrollViews.firstMatch
            let lower = scroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.75))
            let upper = scroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            lower.press(forDuration: 0.05, thenDragTo: upper)
            XCTAssertLessThan(settings.frame.minY, initialSettingsY - 20,
                              "Header should scroll together with list items on Duo")
            capture(app, "GutterTodayScrolled")
            upper.press(forDuration: 0.05, thenDragTo: lower)
        }

        // Expand inline preview and capture to verify scrolling/preview in the Duo gutter.
        row.tap()
        XCTAssertTrue(app.buttons["inlineDetails"].waitForExistence(timeout: 5))
        capture(app, "GutterTodayExpanded")
        row.tap()

        // Verify Library list uses the gutter while search/header stays left of the pillar.
        app.buttons["openLibrary"].tap()
        let libraryRow = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH %@", "libraryResult-")).firstMatch
        let libraryMic = app.buttons["librarySearch-mic"]
        XCTAssertTrue(libraryRow.waitForExistence(timeout: 5))
        XCTAssertTrue(libraryMic.waitForExistence(timeout: 5))
        capture(app, "GutterLibrary")
        if isDuoCover {
            XCTAssertGreaterThan(libraryRow.frame.maxX, libraryMic.frame.maxX + 40,
                                 "Library rows should extend into Duo's trailing gutter while search stays clear")
        }
        let libraryBack = app.buttons["libraryBack"]
        let initialBackY = libraryBack.frame.minY
        let libraryScroll = app.scrollViews.firstMatch
        let libLower = libraryScroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.75))
        let libUpper = libraryScroll.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
        libLower.press(forDuration: 0.05, thenDragTo: libUpper)
        XCTAssertLessThan(libraryBack.frame.minY, initialBackY - 20,
                          "Library header should scroll together with list items")
        libUpper.press(forDuration: 0.05, thenDragTo: libLower)
        XCTAssertTrue(libraryBack.waitForExistence(timeout: 5))
        libraryBack.tap()

        // Verify Journal list uses the gutter too.
        app.buttons["openJournal"].tap()
        XCTAssertTrue(app.staticTexts["JOURNAL"].waitForExistence(timeout: 5))
        capture(app, "GutterJournal")
    }

    func testInlineMotionAndSwap() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--coaching-test", "--motion-test", "--spoken", "dead bug"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])

        func capture(_ title: String) {
            let attachment = XCTAttachment(screenshot: app.screenshot())
            attachment.name = title
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        let stage = app.buttons["motionStage"]
        let details = app.buttons["inlineDetails"]
        let row = app.buttons["planRow-1"]
        let start = app.buttons["startWorkout"]
        let saturday = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Saturday")).firstMatch
        saturday.tap()
        XCTAssertTrue(row.waitForExistence(timeout: 20))
        capture("Closed")
        row.tap()
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Lunge"), stage.label)
        XCTAssertTrue(start.isHittable)
        assertNoIllustrations(app)
        capture("Lunge")
        app.swipeDown()
        app.buttons["openSettings"].tap()
        XCTAssertTrue(app.buttons["settingsGear"].waitForExistence(timeout: 5))
        app.buttons["BackButton"].firstMatch.tap()
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertEqual(stage.value as? String, "Playing")
        let firstFrame = stage.screenshot().pngRepresentation
        let moving = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
            stage.screenshot().pngRepresentation != firstFrame
        }, object: nil)
        wait(for: [moving], timeout: 5)
        capture("AfterSettings")
        details.tap()
        XCTAssertTrue(app.staticTexts["exerciseDetailTitle"].waitForExistence(timeout: 5))
        XCTAssertTrue(stage.waitForExistence(timeout: 4))
        XCTAssertEqual(app.buttons.matching(identifier: "motionStage").count, 1)
        XCTAssertTrue(app.descendants(matching: .any)["motionScrubber"].exists)
        assertNoIllustrations(app)
        capture("DetailDemo")
        app.buttons["detailBack"].tap()
        XCTAssertTrue(details.waitForExistence(timeout: 5))
        stage.tap()
        XCTAssertEqual(stage.value as? String, "Paused")
        stage.swipeLeft()
        let scrub = app.descendants(matching: .any)["motionScrubber"]
        XCTAssertTrue(scrub.waitForExistence(timeout: 3))
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.53, dy: 0.5)).tap()
        XCTAssertEqual(stage.value as? String, "Paused")
        capture("Turned")
        stage.tap()
        XCTAssertEqual(stage.value as? String, "Playing")
        let press = app.buttons["planRow-2"]
        press.tap()
        XCTAssertEqual(app.buttons.matching(identifier: "inlineDetails").count, 1)
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Push"), stage.label)
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.02, dy: 0.5)).tap()
        let firstCue = try XCTUnwrap(scrub.value as? String)
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.98, dy: 0.5)).tap()
        let lastCue = try XCTUnwrap(scrub.value as? String)
        XCTAssertNotEqual(firstCue, lastCue)
        XCTAssertEqual(stage.value as? String, "Paused")
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.56, dy: 0.5)).tap()
        XCTAssertNotEqual(scrub.value as? String, lastCue)
        capture("Push")
        XCTAssertLessThanOrEqual(details.frame.maxY, start.frame.minY)
        let original = press.label
        app.buttons["inlineSwap"].tap()
        let undo = app.buttons["inlineUndo"]
        XCTAssertTrue(undo.waitForExistence(timeout: 5))
        XCTAssertNotEqual(press.label, original)
        press.tap()
        XCTAssertTrue(undo.waitForNonExistence(timeout: 3))
        press.tap()
        XCTAssertTrue(undo.waitForExistence(timeout: 3))
        undo.tap()
        XCTAssertTrue(undo.waitForNonExistence(timeout: 5))
        XCTAssertEqual(press.label, original)
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        press.tap()
        XCTAssertTrue(details.waitForNonExistence(timeout: 3))
        app.swipeDown()
        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Tuesday")).firstMatch.tap()
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        row.tap()
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Wood Chop"), stage.label)
        capture("Chop")
        row.tap()
        app.swipeDown()
        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Wednesday")).firstMatch.tap()
        let steady = app.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(steady.waitForExistence(timeout: 5))
        steady.tap()
        XCTAssertTrue(details.waitForExistence(timeout: 5))
        // The seeded weekly plan uses High Knee March, now a coached demo.
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("March"), stage.label)
        XCTAssertTrue(scrub.exists)
        XCTAssertTrue(start.isHittable)
        steady.tap()
        app.swipeDown()
        app.buttons["openLibrary"].tap()
        speak(app, into: "librarySearch")
        let walk = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Dead Bug")).firstMatch
        XCTAssertTrue(walk.waitForExistence(timeout: 5))
        assertNoIllustrations(app)
        capture("LibrarySearch")
        walk.tap()
        XCTAssertTrue(app.staticTexts["exerciseDetailTitle"].waitForExistence(timeout: 5))
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(stage.label.localizedCaseInsensitiveContains("Dead Bug"), stage.label)
        XCTAssertTrue(scrub.isHittable)
        let avoid = app.buttons["avoidExercise"]
        XCTAssertTrue(avoid.isHittable)
        XCTAssertGreaterThanOrEqual(avoid.frame.minY, scrub.frame.maxY)
        assertNoIllustrations(app)
        capture("LibraryPlayback")
    }

    func testSupersetAfterRelaunchKeepsUnfinishedSetsOnSkip() {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--superset-test"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 20))
        let title = app.buttons["weeklyRoutineTitle"].label
        app.terminate()
        app.launchArguments = Self.english + ["--uitesting", "--superset-test"]
        app.launch()
        let routine = app.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(routine.waitForExistence(timeout: 10))
        XCTAssertEqual(routine.label, title)
        buildAndStart(app)
        skipWarmup(app)
        let stage = app.buttons["motionStage"]
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        let first = stage.label
        let log = app.buttons["logSet"]
        log.tap()
        let second = stage.label
        XCTAssertNotEqual(first, second)
        app.buttons["skipMove"].tap()
        XCTAssertTrue(stage.wait(for: \.label, toEqual: first, timeout: 5))
        log.tap()
        XCTAssertEqual(stage.label, first)
        app.buttons["endWorkout"].tap()
        saveLog(app)
    }

    func testCoachedBlocksAndAlternatingSets() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--coaching-test"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])
        buildAndStart(app, day: "Saturday")
        skipWarmup(app)
        let skip = app.buttons["skipMove"]
        XCTAssertTrue(skip.waitForExistence(timeout: 5))
        skip.tap()
        skip.tap()
        let target = app.staticTexts["ladderTargets"]
        XCTAssertTrue(target.waitForExistence(timeout: 5))
        let demo = app.buttons["motionStage"]
        XCTAssertTrue(demo.waitForExistence(timeout: 5))
        XCTAssertTrue(demo.label.localizedCaseInsensitiveContains("Push"))
        assertNoIllustrations(app)
        let ladder = XCTAttachment(screenshot: app.screenshot())
        ladder.name = "StrengthLogger"
        ladder.lifetime = .keepAlways
        add(ladder)
        for _ in 0..<3 {
            XCTAssertTrue(target.label.contains("8 / 6 / 4"))
            app.buttons["logSet"].tap()
            XCTAssertTrue(target.label.contains("4 / 6 / 8"))
            app.buttons["logSet"].tap()
        }
        app.buttons["finishWorkout"].tap()
        saveLog(app)
        app.buttons["viewJournalEntry"].tap()
        XCTAssertTrue(app.staticTexts["8 reps"].firstMatch.waitForExistence(timeout: 5))
        let entries = app.staticTexts.matching(NSPredicate(format: "label ENDSWITH ' reps'"))
        XCTAssertEqual(entries.allElementsBoundByIndex.map(\.label),
                       ["8 reps", "6 reps", "4 reps", "4 reps", "6 reps", "8 reps"])

        let resumed = launch(reset: false)
        XCTAssertTrue(resumed.buttons["openSettings"].waitForExistence(timeout: 10))
        buildAndStart(resumed, day: "Tuesday")
        let forward = resumed.buttons["Skip to next interval"]
        XCTAssertTrue(forward.waitForExistence(timeout: 5))
        let nextDemo = resumed.buttons["motionStage"]
        XCTAssertTrue(nextDemo.waitForExistence(timeout: 5))
        assertNoIllustrations(resumed)
        let warmup = XCTAttachment(screenshot: resumed.screenshot())
        warmup.name = "WarmUp"
        warmup.lifetime = .keepAlways
        add(warmup)
        skipWarmup(resumed)
        XCTAssertTrue(nextDemo.waitForExistence(timeout: 4))
        assertNoIllustrations(resumed)
        let work = XCTAttachment(screenshot: resumed.screenshot())
        work.name = "WorkClock"
        work.lifetime = .keepAlways
        add(work)
        forward.tap()
        XCTAssertTrue(nextDemo.waitForExistence(timeout: 4))
        XCTAssertTrue(resumed.staticTexts["upNextExercise"].waitForExistence(timeout: 4))
        assertNoIllustrations(resumed)
        let rest = XCTAttachment(screenshot: resumed.screenshot())
        rest.name = "RestPreview"
        rest.lifetime = .keepAlways
        add(rest)
        for _ in 0..<5 { forward.tap() }
        XCTAssertTrue(resumed.staticTexts["punchCue"].waitForExistence(timeout: 5))
        let benchmark = XCTAttachment(screenshot: resumed.screenshot())
        benchmark.lifetime = .keepAlways
        add(benchmark)
    }

    func testStandaloneIntervalTimerRunsFromTopBar() throws {
        let app = launch(reset: true)
        completeSetup(app)
        let openTimer = app.buttons["openTimer"]
        XCTAssertTrue(openTimer.waitForExistence(timeout: 5))
        openTimer.tap()
        let tabata = app.buttons["timerPreset-tabata"]
        XCTAssertTrue(tabata.waitForExistence(timeout: 5))
        tabata.tap()
        XCTAssertEqual(app.staticTexts["standaloneSetupTotal"].label, "3:55")
        app.buttons["startStandaloneTimer"].tap()
        let pause = app.buttons["pauseStandaloneTimer"]
        XCTAssertTrue(pause.waitForExistence(timeout: 5))
        pause.tap()
        XCTAssertTrue(app.buttons["resumeStandaloneTimer"].waitForExistence(timeout: 5))
        XCTAssertEqual(app.staticTexts["standalonePhaseTitle"].label, "Paused")
        app.buttons["resumeStandaloneTimer"].tap()
        XCTAssertTrue(app.buttons["pauseStandaloneTimer"].waitForExistence(timeout: 5))
        app.buttons["skipStandalonePhase"].tap()
        let workPredicate = NSPredicate(format: "label == %@", "Work")
        expectation(for: workPredicate, evaluatedWith: app.staticTexts["standalonePhaseTitle"])
        waitForExpectations(timeout: 5)
        app.buttons["resetStandaloneTimer"].tap()
        XCTAssertTrue(app.buttons["startStandaloneTimer"].waitForExistence(timeout: 5))
        app.buttons["closeStandaloneTimer"].tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 15))
    }

    func testDaySwitchStabilityAndReviewScreens() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--coaching-test", "--motion-test"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])

        let optionsButton = app.buttons["dayOptions"]
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 20))
        XCTAssertGreaterThanOrEqual(optionsButton.frame.height, 43.9)
        let summary = app.staticTexts["daySummary"]
        XCTAssertTrue(summary.waitForExistence(timeout: 5))
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("35 min"), summary.label)
        let satY = optionsButton.frame.minY
        let satSummaryY = summary.frame.minY
        capture(app, "Review-TodayStrength")

        // Switch across workout days and Rest and verify stable summary/options vertical position (no jitter).
        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Tuesday")).firstMatch.tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))
        XCTAssertEqual(optionsButton.frame.minY, satY, accuracy: 1.0)
        XCTAssertEqual(optionsButton.value as? String, "25 minutes, warm-up Standard")
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("25 min"), summary.label)
        capture(app, "Review-TodayHIIT")

        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Wednesday")).firstMatch.tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))
        XCTAssertEqual(optionsButton.frame.minY, satY, accuracy: 1.0)
        optionsButton.tap()
        XCTAssertTrue(app.buttons["30 min"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Warm-up")).firstMatch.exists && !app.buttons["Warm-up only"].exists)
        XCTAssertTrue(app.buttons["Warm-up only"].exists)
        app.buttons["30 min"].tap()

        // Rest day now shows Options, 00 WARM-UP row, and START WARM-UP CTA.
        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Friday")).firstMatch.tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))
        XCTAssertEqual(optionsButton.frame.minY, satY, accuracy: 1.0)
        XCTAssertEqual(summary.frame.minY, satSummaryY, accuracy: 1.0)
        XCTAssertTrue(app.buttons["warmupSteps"].waitForExistence(timeout: 5))
        let startWarmupOnly = app.buttons["startWarmupOnly"]
        XCTAssertTrue(startWarmupOnly.waitForExistence(timeout: 5))
        capture(app, "Review-RestDay")
        // Launch standalone warm-up from Rest day, verify amber warm-up timer, and return to Today via END.
        startWarmupOnly.tap()
        XCTAssertTrue(app.staticTexts["standaloneWarmupCountdown"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["warmupExercise"].exists)
        capture(app, "Review-StandaloneWarmup")
        app.buttons["endStandaloneWarmup"].tap()
        XCTAssertTrue(startWarmupOnly.waitForExistence(timeout: 5))

        app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Saturday")).firstMatch.tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))
        XCTAssertEqual(optionsButton.frame.minY, satY, accuracy: 1.0)

        // Open move row: verify move title, motion stage, and START remain on screen.
        let row1 = app.buttons["planRow-1"]
        XCTAssertTrue(row1.waitForExistence(timeout: 5))
        row1.tap()
        let stage = app.buttons["motionStage"]
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["startWorkout"].isHittable)
        capture(app, "Review-OpenMoveRow")
        row1.tap()
        app.swipeDown()

        // Options menu open -> Warm-up submenu open -> switch to Hip Flexor & Mobility (6 min, summary becomes 36 MIN).
        let warmupRow = app.buttons["warmupSteps"]
        XCTAssertTrue(warmupRow.waitForExistence(timeout: 5))
        let satWarmupY = warmupRow.frame.minY
        optionsButton.tap()
        XCTAssertTrue(app.buttons["50 min"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["New workout"].exists)
        XCTAssertTrue(app.buttons["Warm-up only"].exists)
        capture(app, "Review-OptionsMenu")
        let warmupMenu = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Warm-up")).firstMatch
        XCTAssertTrue(warmupMenu.exists)
        warmupMenu.tap()
        let hipFlexorOption = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Hip Flexor & Mobility")).firstMatch
        XCTAssertTrue(hipFlexorOption.waitForExistence(timeout: 5))
        capture(app, "Review-WarmupSubmenu")
        hipFlexorOption.tap()
        XCTAssertTrue(summary.label.localizedCaseInsensitiveContains("36 min") || NSPredicate(format: "label CONTAINS[c] '36 min'").evaluate(with: summary) || {
            let exp = expectation(for: NSPredicate(format: "label CONTAINS[c] '36 min'"), evaluatedWith: summary)
            wait(for: [exp], timeout: 5)
            return true
        }())
        XCTAssertEqual(optionsButton.value as? String, "36 minutes, warm-up Hip Flexor & Mobility")
        capture(app, "Review-TodayHipPreset")

        // Verify Warm-up only from Options runs the chosen hip preset and leaves Saturday unstarted.
        optionsButton.tap()
        app.buttons["Warm-up only"].tap()
        XCTAssertTrue(app.staticTexts["standaloneWarmupCountdown"].waitForExistence(timeout: 5))
        app.buttons["endStandaloneWarmup"].tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))

        // Verify New workout keeps the Hip Flexor & Mobility preset with zero layout shift, then Undo restores.
        optionsButton.tap()
        app.buttons["New workout"].tap()
        let undoRebuild = app.buttons["undoWorkoutRebuild"]
        XCTAssertTrue(undoRebuild.waitForExistence(timeout: 15))
        XCTAssertEqual(optionsButton.value as? String, "36 minutes, warm-up Hip Flexor & Mobility")
        XCTAssertEqual(undoRebuild.frame.minY, satY, accuracy: 1.0)
        XCTAssertEqual(warmupRow.frame.minY, satWarmupY, accuracy: 1.0)
        capture(app, "Review-UndoBanner")
        undoRebuild.tap()
        XCTAssertTrue(undoRebuild.waitForNonExistence(timeout: 5))
        XCTAssertEqual(warmupRow.frame.minY, satWarmupY, accuracy: 1.0)

        // Settings warm-up group capture.
        app.buttons["openSettings"].tap()
        XCTAssertTrue(app.buttons["settingsWarmup-backFriendly"].waitForExistence(timeout: 5))
        capture(app, "Review-SettingsWarmup")
        app.buttons["BackButton"].firstMatch.tap()
        XCTAssertTrue(optionsButton.waitForExistence(timeout: 5))

        // Timer in work phase (Tuesday HIIT).
        buildAndStart(app, day: "Tuesday")
        skipWarmup(app)
        XCTAssertTrue(app.staticTexts["timerCountdown"].waitForExistence(timeout: 5))
        capture(app, "Review-TimerWork")
        app.buttons["Close timer"].tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 5))
        // Started day keeps Options enabled for Warm-up only; Length & New workout are disabled inside.
        XCTAssertTrue(optionsButton.exists)
        XCTAssertTrue(optionsButton.isEnabled)
        XCTAssertEqual(optionsButton.frame.minY, satY, accuracy: 1.0)
        capture(app, "Review-StartedDay")

        // Strength logger + Done (Saturday).
        buildAndStart(app, day: "Saturday")
        skipWarmup(app)
        XCTAssertTrue(app.buttons["logSet"].waitForExistence(timeout: 5))
        capture(app, "Review-StrengthLogger")
        app.buttons["logSet"].tap()
        app.buttons["endWorkout"].tap()
        XCTAssertTrue(app.buttons["saveWorkoutLog"].waitForExistence(timeout: 5))
        capture(app, "Review-Done")
        app.buttons["saveWorkoutLog"].tap()
        XCTAssertTrue(app.staticTexts["sessionLogged"].waitForExistence(timeout: 10))
        XCTAssertTrue(optionsButton.exists, "Logged day keeps Options for Warm-up only")
        XCTAssertEqual(summary.frame.minY, satSummaryY, accuracy: 1.0)
    }

    func testScrollWhileDemoPlaying() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--coaching-test", "--motion-test"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])

        let saturday = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "Saturday")).firstMatch
        XCTAssertTrue(saturday.waitForExistence(timeout: 10))
        saturday.tap()

        let row0 = app.buttons["weeklyRoutineTitle"]
        let row1 = app.buttons["planRow-1"]
        XCTAssertTrue(row1.waitForExistence(timeout: 20))
        row1.tap()

        let stage = app.buttons["motionStage"]
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertEqual(stage.value as? String, "Playing")

        // Wait until at least one animated frame renders so playback is actively ticking at 60Hz.
        let firstFrame = stage.screenshot().pngRepresentation
        let playingExpectation = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
            stage.screenshot().pngRepresentation != firstFrame
        }, object: nil)
        wait(for: [playingExpectation], timeout: 5)

        let yStart = row0.frame.minY

        // 1. Scroll DOWN (drag finger UP) starting on the visible upper half of the playing 3D stage.
        //    (Using dy=0.35 -> 0.05 stays strictly above the fixed bottom START bar.)
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.15)))
        let yAfterScrollDown = row0.frame.minY
        XCTAssertLessThan(yAfterScrollDown, yStart - 120,
                          "Drag UP on playing stage must scroll down (start=\(yStart), after=\(yAfterScrollDown))")

        // 2. Scroll BACK UP (drag finger DOWN) starting directly on the playing 3D stage (Willem's exact repro!).
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.80)))
        let yAfterScrollUp = row0.frame.minY
        XCTAssertGreaterThan(yAfterScrollUp, yAfterScrollDown + 120,
                             "Drag DOWN on playing stage must scroll back up (down=\(yAfterScrollDown), up=\(yAfterScrollUp))")

        // 3. Scroll down again so the scrubber and Details button are centered in the viewport,
        //    then verify vertical drags starting directly on the scrubber scroll back UP cleanly.
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.12)))
        let yWithScrubberCentered = row0.frame.minY
        let scrub = app.descendants(matching: .any)["motionScrubber"]
        XCTAssertTrue(scrub.waitForExistence(timeout: 3))
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.80)))
        let yAfterScrubScrollUp = row0.frame.minY
        XCTAssertGreaterThan(yAfterScrubScrollUp, yWithScrubberCentered + 80,
                             "Vertical drag starting on scrubber must scroll back up (centered=\(yWithScrubberCentered), up=\(yAfterScrubScrollUp))")

        // Bring stage + scrubber + Details back into the center of the viewport.
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.12)))

        // 4. Horizontal drag on the stage orbits the 3D athlete without scrolling vertically.
        stage.tap()
        XCTAssertEqual(stage.value as? String, "Paused")
        let yBeforeOrbit = row0.frame.minY
        let beforeOrbitFrame = stage.screenshot().pngRepresentation
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.8, dy: 0.5))
            .press(forDuration: 0.02, thenDragTo: stage.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)))
        XCTAssertEqual(row0.frame.minY, yBeforeOrbit, accuracy: 5.0, "Horizontal orbit should not scroll vertically")
        XCTAssertNotEqual(stage.screenshot().pngRepresentation, beforeOrbitFrame, "Horizontal orbit drag must rotate the 3D view")

        // 5. Horizontal drag on the scrubber seeks cleanly across teaching stops.
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            .press(forDuration: 0.02, thenDragTo: scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.05, dy: 0.5)))
        let startCue = try XCTUnwrap(scrub.value as? String)
        scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.1, dy: 0.5))
            .press(forDuration: 0.02, thenDragTo: scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)))
        let endCue = try XCTUnwrap(scrub.value as? String)
        XCTAssertNotEqual(startCue, endCue, "Horizontal drag on scrubber must seek across teaching stops")

        // 6. Tap resumes playback, and scrolling while a warm-up demo is playing also works.
        stage.tap()
        XCTAssertEqual(stage.value as? String, "Playing")
        // Scroll back to top so the Warm-up row is reachable, open a warm-up demo, and verify vertical drags on it.
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.85)))
        let warmupRow = app.buttons["warmupSteps"]
        XCTAssertTrue(warmupRow.waitForExistence(timeout: 5))
        warmupRow.tap()
        let firstWarmupStep = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH %@", "warmupStep-")).firstMatch
        XCTAssertTrue(firstWarmupStep.waitForExistence(timeout: 5))
        firstWarmupStep.tap()
        XCTAssertTrue(stage.waitForExistence(timeout: 5))
        XCTAssertEqual(stage.value as? String, "Playing")
        let warmupBeforeDown = warmupRow.frame.minY
        // Scroll down moderately so the warm-up demo stays visibly on screen, then scroll back up from the demo.
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.32)))
        let warmupAfterDown = warmupRow.frame.minY
        XCTAssertLessThan(warmupAfterDown, warmupBeforeDown - 80,
                          "Warm-up demo drag UP must scroll down (before=\(warmupBeforeDown), after=\(warmupAfterDown))")
        stage.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.7))
            .press(forDuration: 0.02, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.85)))
        let warmupAfterUp = warmupRow.frame.minY
        XCTAssertGreaterThan(warmupAfterUp, warmupAfterDown + 80,
                             "Warm-up demo drag DOWN must scroll back up (down=\(warmupAfterDown), up=\(warmupAfterUp))")
    }

    func testLeaveStrengthWorkoutModal() throws {
        let app = XCUIApplication()
        app.launchArguments = Self.english + ["--uitesting", "--reset-test-state", "--coaching-test", "--motion-test"]
        app.launch()
        completeSetup(app, adding: ["Dumbbell"])

        buildAndStart(app, day: "Saturday")
        skipWarmup(app)
        let logSet = app.buttons["logSet"]
        XCTAssertTrue(logSet.waitForExistence(timeout: 5))

        let close = app.buttons["Close workout"]
        XCTAssertTrue(close.waitForExistence(timeout: 5))
        close.tap()

        // Must present a centered modal alert rather than an off-center popover/action sheet.
        let alert = app.alerts["Leave this workout?"]
        XCTAssertTrue(alert.waitForExistence(timeout: 3), "Leave workout must present a centered alert modal")
        let contentMidX = logSet.frame.midX
        XCTAssertEqual(alert.frame.midX, contentMidX, accuracy: 20.0,
                       "Leave workout modal must align with content center (alert=\(alert.frame), contentMidX=\(contentMidX), app=\(app.frame))")

        alert.buttons["Cancel"].tap()
        XCTAssertTrue(alert.waitForNonExistence(timeout: 3))
        XCTAssertTrue(logSet.exists)

        close.tap()
        XCTAssertTrue(alert.waitForExistence(timeout: 3))
        alert.buttons["Leave workout"].tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 5))

        // Verify Rebuild Week sheet keeps the note box clean without the verbose helper paragraph.
        app.buttons["rebuildWeek"].tap()
        let noteField = app.descendants(matching: .any)["rebuildWeekNote"].firstMatch
        XCTAssertTrue(noteField.waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "Guide unstarted workouts")).firstMatch.exists)
        app.buttons["Close"].tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 5))
    }

    func testDemoAthleteOnboardingAndSettingsSwitchPreservesPlan() {
        let app = launch(reset: true)
        completeSetup(app, avatar: "female")

        let titleButton = app.buttons["weeklyRoutineTitle"]
        XCTAssertTrue(titleButton.waitForExistence(timeout: 20))
        let originalTitle = titleButton.label

        // Switch avatar in Settings and confirm the existing workout is untouched.
        app.buttons["openSettings"].tap()
        let settingsAthlete = app.buttons["settingsAthlete"]
        XCTAssertTrue(settingsAthlete.waitForExistence(timeout: 5))
        XCTAssertTrue(settingsAthlete.label.contains("Female"), settingsAthlete.label)
        settingsAthlete.tap()

        let female = app.buttons["athlete-female"]
        let male = app.buttons["athlete-male"]
        XCTAssertTrue(female.waitForExistence(timeout: 5))
        XCTAssertTrue(female.isSelected)
        XCTAssertTrue(app.otherElements["athletePreview"].exists)
        capture(app, "SettingsAthleteFemale")

        male.tap()
        XCTAssertTrue(male.isSelected)
        XCTAssertFalse(female.isSelected)
        capture(app, "SettingsAthleteMale")

        app.buttons["athleteDone"].tap()
        XCTAssertTrue(settingsAthlete.waitForExistence(timeout: 5))
        XCTAssertTrue(settingsAthlete.label.contains("Male"), settingsAthlete.label)
        app.navigationBars.buttons.firstMatch.tap()

        XCTAssertTrue(titleButton.waitForExistence(timeout: 5))
        XCTAssertEqual(titleButton.label, originalTitle, "Switching demo athlete must not alter planned workouts")

        // Verify persistence across relaunch without affecting setup completion.
        app.terminate()
        let relaunched = launch(reset: false)
        XCTAssertTrue(relaunched.buttons["openSettings"].waitForExistence(timeout: 15))
        relaunched.buttons["openSettings"].tap()
        let persisted = relaunched.buttons["settingsAthlete"]
        XCTAssertTrue(persisted.waitForExistence(timeout: 5))
        XCTAssertTrue(persisted.label.contains("Male"), persisted.label)
    }
}
