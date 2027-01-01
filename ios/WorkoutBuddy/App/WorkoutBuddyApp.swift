import Combine
import SwiftUI

@main struct WorkoutBuddyApp: App {
    @State private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase
    var body: some Scene {
        WindowGroup {
            RootView()
                .measureViewport()
                .environment(model)
                .tint(Theme.paper)
                .preferredColorScheme(.dark)
                .task {
                    #if DEBUG
                    if ProcessInfo.processInfo.arguments.contains("--bge-week-benchmark") {
                        let documents = URL.documentsDirectory
                        do {
                            try await WeeklyBenchmark.run(releaseResources: Bundle.main.bundleURL, bgeResources: Bundle.main.bundleURL,
                                installedAssets: documents.appending(path: "BenchmarkAssets"), output: documents.appending(path: "weekly-benchmark.json"))
                        } catch {
                            try? Data(String(describing: error).utf8).write(to: documents.appending(path: "weekly-benchmark-error.txt"))
                        }
                        return
                    }
                    #endif
                    await model.start()
                }
                .task(id: model.isReady) {
                    if model.isReady { await model.checkContent(.initialMotions) }
                }
                .onChange(of: scenePhase) { _, phase in
                    if phase == .active { Task { await model.refreshDay() } }
                    if phase == .background { model.pauseAssetDownload(); model.releaseInferenceMemory() }
                }
                .onReceive(NotificationCenter.default.publisher(for: .NSCalendarDayChanged)
                    .merge(with: NotificationCenter.default.publisher(for: UIApplication.significantTimeChangeNotification))
                    .receive(on: DispatchQueue.main)) { _ in
                    Task { await model.refreshDay() }
                }
                .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                    model.releaseInferenceMemory(underPressure: true)
                }
                .alert("Something needs attention", isPresented: Binding(get: { model.error != nil }, set: { if !$0 { model.error = nil } })) {
                    Button("OK") { model.error = nil }
                } message: { Text(model.error ?? "") }
        }
    }
}
