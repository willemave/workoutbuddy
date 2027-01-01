import Foundation
import Testing
@testable import WorkoutCore

@Test func athleteAvatarContractAndDefaults() throws {
    #expect(AthleteAvatar.allCases == [.male, .female])
    #expect(AthleteAvatar.male.resourceName == "Athlete")
    #expect(AthleteAvatar.female.resourceName == "AthleteFemale")

    for avatar in AthleteAvatar.allCases {
        let encoded = try JSONEncoder().encode(avatar)
        let decoded = try JSONDecoder().decode(AthleteAvatar.self, from: encoded)
        #expect(decoded == avatar)
    }
}
