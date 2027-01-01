import Foundation
import WorkoutCore

// WorkoutCore keeps English names because the planner and Head 1 read them.
// Screens show these localized labels instead.

extension WorkoutKind {
    var localizedTitle: String {
        switch self {
        case .strength: String(localized: "Strength")
        case .hiit: String(localized: "HIIT")
        case .zone2: String(localized: "Zone 2")
        }
    }
}

extension AthleteAvatar {
    var localizedTitle: String {
        switch self {
        case .male: String(localized: "Male", comment: "Demo athlete selection")
        case .female: String(localized: "Female", comment: "Demo athlete selection")
        }
    }
}

extension WarmupStyle {
    var localizedTitle: String {
        switch self {
        case .standard: String(localized: "Standard", comment: "Warm-up style")
        case .backFriendly: String(localized: "Back-Friendly Reset")
        case .hipFlexor: String(localized: "Hip Flexor & Mobility")
        case .hipPreWorkout: String(localized: "Hip Pre-Workout")
        }
    }

    var localizedSubtitle: String {
        switch self {
        case .standard: String(localized: "Full body, with jumps")
        case .backFriendly: String(localized: "Gentle, for a sore lower back")
        case .hipFlexor: String(localized: "Opens and strengthens the hips")
        case .hipPreWorkout: String(localized: "Hips first, no jumps")
        }
    }
}

extension WarmupPhase {
    var localizedTitle: String {
        switch self {
        case .raise: String(localized: "raise", comment: "Warm-up phase: raise the heart rate")
        case .mobilize: String(localized: "mobilize", comment: "Warm-up phase: loosen the joints")
        case .prime: String(localized: "prime", comment: "Warm-up phase: activate the muscles")
        }
    }
}

extension InstallProgress.Step {
    var localizedText: String {
        switch self {
        case .startup: String(localized: "Checking your local files…")
        case .checking(.library): String(localized: "Checking exercise library…")
        case .checking(.onDeviceAI): String(localized: "Checking on-device AI…")
        case .downloading(.library): String(localized: "Downloading exercise library…")
        case .downloading(.onDeviceAI): String(localized: "Downloading on-device AI…")
        }
    }
}

extension Error {
    /// What the app shows for this error, in the app's language. WorkoutCore's own descriptions stay English for logs.
    var userMessage: String {
        switch self {
        case let error as WorkoutError: error.localizedMessage
        case let error as AssetError: error.localizedMessage
        case let error as CoachDecision.UnavailableEquipment:
            String(localized: "Your current workout limits don’t allow \(error.missing.sorted().map(CatalogLocalization.shared.equipment).formatted(.list(type: .and))). Update it or relax the equipment limit.")
        default: localizedDescription
        }
    }
}

private extension WorkoutError {
    var localizedMessage: String {
        switch self {
        case .database(let message): String(localized: "Storage error: \(message)")
        case .invalidPreferences: String(localized: "Choose 1–7 workout days, an average of 10–90 minutes per day, and HIIT intervals of 10–180 s on and 5–180 s rest.")
        case .invalidLog: String(localized: "Mark at least one exercise complete and enter valid minutes and effort.")
        case .invalidProposal: String(localized: "The model's workout did not pass validation.")
        case .noCandidates: String(localized: "The planner couldn’t find a workout for this day in the exercise catalog. Try again.")
        case .weekComplete: String(localized: "Your planned sessions or minute target are complete for this week. Adjust your plan to add more.")
        case .draftUnavailable: String(localized: "This workout has changed. Open the current workout from your week.")
        case .modelUnavailable: String(localized: "Weekly planning requires the on-device model. Check that the app’s model download is complete.")
        case .modelContextTooLong: String(localized: "The local model input is too long. Please shorten your note or training goal.")
        case .modelTimedOut: String(localized: "The local model took too long or returned an incomplete response. Please try again.")
        case .invalidStrengthSet: String(localized: "For each completed strength exercise, add the sets you did and enter reps and weight. Use 0 for bodyweight.")
        case .busy: String(localized: "Another generation is still finishing. Please try again shortly.")
        }
    }
}

private extension AssetError {
    var localizedMessage: String {
        switch self {
        case .invalid(let detail): String(localized: "The workout files didn’t pass a check. Check for updates to repair. (\(detail))")
        case .downloadRequired: String(localized: "Download the exercise library and local AI to get started.")
        case .diskSpace: String(localized: "There is not enough free storage to install this release. Free some space and retry.")
        }
    }
}
