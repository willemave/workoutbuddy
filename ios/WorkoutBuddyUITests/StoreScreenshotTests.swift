import XCTest

/// Walks the four App Store screens (welcome, week, today, demo) in one language and attaches each as a screenshot.
/// Controls are found by identifier so the walk works in every launch language. Pick the language with
/// `TEST_RUNNER_STORE_LANGUAGE=de xcodebuild test …`; it runs in English otherwise.
@MainActor final class StoreScreenshotTests: XCTestCase {
    private static let regions = ["en": "en_US", "es": "es_ES", "fr": "fr_FR", "de": "de_DE", "it": "it_IT",
                                  "pt-BR": "pt_BR", "ja": "ja_JP", "ko": "ko_KR"]

    func testStoreScreens() throws {
        let language = ProcessInfo.processInfo.environment["STORE_LANGUAGE"] ?? "en"
        let region = try XCTUnwrap(Self.regions[language], "No region for STORE_LANGUAGE \(language)")
        let app = XCUIApplication()
        app.launchArguments = ["-AppleLanguages", "(\(language))", "-AppleLocale", region,
                               "--uitesting", "--reset-test-state", "--spoken", "kettlebell swing"]
        app.launch()

        let start = app.buttons["welcomeStart"]
        XCTAssertTrue(start.waitForExistence(timeout: 15))
        capture(app, "\(language)-1-welcome")
        start.tap()

        let kettlebell = app.buttons["gear-Kettlebell"]
        XCTAssertTrue(kettlebell.waitForExistence(timeout: 15))
        XCTAssertTrue(kettlebell.wait(for: \.isHittable, toEqual: true, timeout: 5))
        kettlebell.tap()
        app.buttons["onboardingNext"].tap()

        XCTAssertTrue(app.buttons["athlete-male"].waitForExistence(timeout: 5))
        app.buttons["onboardingNext"].tap()

        let finish = app.buttons["finishSetup"]
        XCTAssertTrue(finish.waitForExistence(timeout: 5))
        capture(app, "\(language)-3-week")
        finish.tap()

        // Saturday is a 30-minute strength day in the default preset.
        let saturday = app.buttons["weekDay-7"]
        XCTAssertTrue(saturday.waitForExistence(timeout: 10))
        saturday.tap()
        XCTAssertTrue(app.buttons["startWorkout"].waitForExistence(timeout: 15))
        capture(app, "\(language)-2-today")

        app.buttons["openLibrary"].tap()
        let mic = app.buttons["librarySearch-mic"]
        XCTAssertTrue(mic.waitForExistence(timeout: 5))
        mic.tap()
        let swing = app.buttons["libraryResult-kettlebell-swing"]
        XCTAssertTrue(swing.waitForExistence(timeout: 15))
        swing.tap()
        XCTAssertTrue(app.buttons["motionStage"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["exerciseDetailTitle"].exists)
        capture(app, "\(language)-4-demo")
    }

    private func capture(_ app: XCUIApplication, _ name: String) {
        let image = XCTAttachment(screenshot: app.screenshot())
        image.name = name
        image.lifetime = .keepAlways
        add(image)
    }
}
