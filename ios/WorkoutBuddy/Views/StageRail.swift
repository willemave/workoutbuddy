import SwiftUI
import UIKit
import WorkoutCore

/// Two columns for wide landscape windows (`isSplitLayout`): controls or a list at the left,
/// the 3D stage rail at the right. The pair is capped and centred on iPad landscape.
struct StageSplit<Leading: View, Trailing: View>: View {
    @ViewBuilder var leading: Leading
    @ViewBuilder var trailing: Trailing

    var body: some View {
        HStack(alignment: .top, spacing: 28) {
            leading
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            trailing
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                // The rail sizes its stage from the column, so the iPad 1.6× growth must not apply.
                .environment(\.stageScaleOverride, 1)
        }
        .padding(.horizontal, 22)
        .frame(maxWidth: 1000)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The selected row beside a stage rail: a tile and a bar at the left, drawn past the list margin.
struct RailSelection: ViewModifier {
    let selected: Bool

    func body(content: Content) -> some View {
        content
            .background { if selected { Theme.selectedTile.padding(.horizontal, -10) } }
            .overlay(alignment: .leading) {
                if selected { Rectangle().fill(Theme.paper).frame(width: 3).offset(x: -10) }
            }
            .accessibilityAddTraits(selected ? .isSelected : [])
            .accessibilityHint("Show this move on the stage")
    }
}

/// On a narrow timer screen the stage takes the height the scroll view has left after the clock
/// and the move name, so the name and the whole figure stay above the pinned controls.
struct StageFit {
    var viewport: CGFloat = 0
    var clock: CGFloat = 0
    var info: CGFloat = 0
    /// The countdown's measured height and the font size it was drawn at.
    var countdown: CGFloat = 0
    var countdownFont: CGFloat = 0

    /// The `height` to give MotionStage, which scales it by `scale`. Uses `fallback` until measured.
    func height(fallback: CGFloat, gaps: CGFloat, scale: CGFloat) -> CGFloat {
        guard viewport > 0 else { return fallback }
        let free = viewport - clock - info - gaps
        return min(360, max(80, free)) / scale
    }

    /// Shrinks the countdown before the stage drops below `stageFloor`. Everything it reads is
    /// independent of the font size it returns, so the layout settles in one pass.
    func countdownFont(range: ClosedRange<CGFloat>, gaps: CGFloat, stageFloor: CGFloat = 120) -> CGFloat {
        guard viewport > 0, countdown > 0, countdownFont > 0 else { return range.upperBound }
        let room = viewport - (clock - countdown) - info - gaps - stageFloor
        return min(range.upperBound, max(range.lowerBound, room * countdownFont / countdown))
    }
}

extension View {
    func measuredHeight(_ action: @escaping (CGFloat) -> Void) -> some View {
        onGeometryChange(for: CGFloat.self) { $0.size.height } action: { action($0.rounded()) }
    }

    /// The height a scroll view shows. Its size already leaves out the bars pinned with `safeAreaInset`.
    func visibleHeight(_ action: @escaping (CGFloat) -> Void) -> some View {
        measuredHeight(action)
    }
}
