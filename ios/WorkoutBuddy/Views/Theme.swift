import SwiftUI
import WorkoutCore

/// Night Board (Mellow Kite): deep charcoal ground, discrete rounded tiles, cream rules, high-contrast orange and amber.
enum Theme {
    static let ink = Color(red: 0.039, green: 0.039, blue: 0.039)      // #0a0a0a
    static let stage = Color.black                                      // #000000
    static let paper = Color(white: 0.929)                              // #ededed
    static let rule = Color(red: 0.925, green: 0.914, blue: 0.882)     // #ece9e1
    static let orange = Color(red: 1, green: 0.329, blue: 0)           // #ff5400
    static let amber = Color(red: 1, green: 0.816, blue: 0)            // #ffd000
    static let green = Color(red: 0.357, green: 0.89, blue: 0.49)      // #5be37d
    static let tile = Color(white: 0.105)
    static let selectedTile = Color(white: 0.11)                        // #1c1c1c
    static let restRing = Color(white: 0.302)                           // #4d4d4d
    static let line = Color(white: 0.24)                                // #3d3d3d
    static let border = Color(white: 0.40)                              // #666666
    static let searchRing = Color(white: 0.60)                          // #999999
    static let muted = Color(white: 0.50)                               // #808080 (AA on #0a0a0a)
    static let dim = Color(white: 0.56)
    static let cardRadius: CGFloat = 6
    static let ctaRadius: CGFloat = 8
    static let chevronColumnWidth: CGFloat = 12

    static func display(_ size: CGFloat, relativeTo style: Font.TextStyle = .largeTitle) -> Font {
        .custom(script.display, size: size, relativeTo: style)
    }
    /// Countdown digits only, so Anton covers every language.
    static func displayFixed(_ size: CGFloat) -> Font { .custom("Anton-Regular", fixedSize: size) }
    static func mono(_ size: CGFloat, bold: Bool = false) -> Font {
        .custom(bold ? script.monoBold : script.mono, size: size, relativeTo: .caption)
    }

    /// Anton and JetBrains Mono have no Japanese or Korean glyphs, so those UI languages use the system's own
    /// heaviest CJK faces instead of a thin per-glyph fallback.
    private struct ScriptFonts { let display, mono, monoBold: String }
    private static let script: ScriptFonts = {
        switch AppLanguage.current.languageCode {
        case .japanese?: ScriptFonts(display: "HiraginoSans-W8", mono: "HiraginoSans-W3", monoBold: "HiraginoSans-W6")
        case .korean?: ScriptFonts(display: "AppleSDGothicNeo-Bold", mono: "AppleSDGothicNeo-Regular", monoBold: "AppleSDGothicNeo-Bold")
        default: ScriptFonts(display: "Anton-Regular", mono: "JetBrainsMono-Regular", monoBold: "JetBrainsMono-Bold")
        }
    }()
    static func rowNumber(_ size: CGFloat = 28) -> Font {
        .system(size: size, weight: .black).monospacedDigit()
    }
    static func color(for kind: WorkoutKind?) -> Color {
        switch kind {
        case .strength?: paper
        case .hiit?: orange
        case .zone2?: amber
        case nil: muted
        }
    }
}

extension Int {
    /// 1:05, 12:40
    var clockLabel: String { String(format: "%d:%02d", self / 60, self % 60) }
    /// Nearest whole minute (at least 1) for displaying rendered/elapsed workout durations consistently.
    var roundedMinutes: Int { Swift.max(1, Int((Double(self) / 60).rounded())) }
}

/// Condensed all-caps headline. Like `Text`, a literal is a localized key and a `String` value is shown verbatim.
struct Display: View {
    let text: Text
    var size: CGFloat = 52
    var color: Color = Theme.paper
    init(_ key: LocalizedStringKey, size: CGFloat = 52, color: Color = Theme.paper) {
        self.init(text: Text(key), size: size, color: color)
    }
    @_disfavoredOverload
    init(_ content: some StringProtocol, size: CGFloat = 52, color: Color = Theme.paper) {
        self.init(text: Text(content), size: size, color: color)
    }
    private init(text: Text, size: CGFloat, color: Color) { self.text = text; self.size = size; self.color = color }
    var body: some View {
        text.textCase(.uppercase).font(Theme.display(size)).foregroundStyle(color).lineSpacing(0)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// A big two-line title translated as one sentence, so each language can order its words.
/// The first line break in the translation splits the lines; the second line takes `accent`.
struct TwoLineTitle: View {
    let first: String
    let second: String
    var size: CGFloat = 52
    var accent: Color = Theme.paper
    init(_ title: LocalizedStringResource, size: CGFloat = 52, accent: Color = Theme.paper) {
        let lines = String(localized: title).split(separator: "\n", maxSplits: 1)
        first = lines.first.map(String.init) ?? ""
        second = lines.dropFirst().first.map(String.init) ?? ""
        self.size = size
        self.accent = accent
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Display(first, size: size)
            if !second.isEmpty { Display(second, size: size, color: accent) }
        }
        .accessibilityElement(children: .combine)
    }
}

/// Small uppercase monospaced label. Like `Text`, a literal is a localized key and a `String` value is shown verbatim.
struct Mono: View {
    let text: Text
    var size: CGFloat = 11
    var bold = true
    var color: Color = Theme.paper
    init(_ key: LocalizedStringKey, size: CGFloat = 11, bold: Bool = true, color: Color = Theme.paper) {
        self.init(text: Text(key), size: size, bold: bold, color: color)
    }
    @_disfavoredOverload
    init(_ content: some StringProtocol, size: CGFloat = 11, bold: Bool = true, color: Color = Theme.paper) {
        self.init(text: Text(content), size: size, bold: bold, color: color)
    }
    private init(text: Text, size: CGFloat, bold: Bool, color: Color) {
        self.text = text; self.size = size; self.bold = bold; self.color = color
    }
    var body: some View {
        text.textCase(.uppercase).font(Theme.mono(size, bold: bold)).tracking(size * 0.1).foregroundStyle(color)
    }
}

/// Label row above a heavy rule, used at the top of every screen.
struct TopRule<Leading: View, Trailing: View>: View {
    var color: Color = Theme.rule
    @ViewBuilder var leading: Leading
    @ViewBuilder var trailing: Trailing
    var body: some View {
        VStack(spacing: 8) {
            HStack { leading; Spacer(); trailing }
            Rectangle().fill(color).frame(height: 3)
        }
    }
}
extension TopRule where Leading == Mono, Trailing == Mono {
    init(_ leading: LocalizedStringKey, _ trailing: LocalizedStringKey, color: Color = Theme.paper, ruleColor: Color? = nil) {
        self.color = ruleColor ?? Theme.rule
        self.leading = Mono(leading, color: color)
        self.trailing = Mono(trailing, color: color)
    }
    /// A trailing value shown as is, such as a clock.
    @_disfavoredOverload
    init(_ leading: LocalizedStringKey, _ trailing: some StringProtocol, color: Color = Theme.paper, ruleColor: Color? = nil) {
        self.color = ruleColor ?? Theme.rule
        self.leading = Mono(leading, color: color)
        self.trailing = Mono(trailing, color: color)
    }
}

/// Compact orange call to action pinned above the bottom safe area.
struct BottomCTA: View {
    let title: LocalizedStringKey
    var symbol = "arrow.right"
    var enabled = true
    /// Stable English handle for UI tests; the title is localized.
    let identifier: String
    /// The split layout's left column already has its own margin.
    var horizontalPadding: CGFloat = 22
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack {
                Text(title)
                    .textCase(.uppercase)
                    .font(Theme.display(22, relativeTo: .title3))
                    .multilineTextAlignment(.leading)
                Spacer()
                Image(systemName: symbol).font(.title3.weight(.bold))
            }
            .foregroundStyle(enabled ? Theme.stage : Theme.paper)
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, minHeight: 48)
            .background(Theme.orange.opacity(enabled ? 1 : 0.35))
            .clipShape(RoundedRectangle(cornerRadius: Theme.ctaRadius))
            .contentShape(RoundedRectangle(cornerRadius: Theme.ctaRadius))
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .accessibilityIdentifier(identifier)
        .padding(.horizontal, horizontalPadding)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .readableWidth()
        .bottomFade()
    }
}

/// Round outline icon button (top bar, timer controls).
struct RingIcon: View {
    let systemName: String
    var size: CGFloat = 34
    var color: Color = Theme.paper
    var body: some View {
        ZStack {
            Circle().stroke(color, lineWidth: 2)
            Image(systemName: systemName).font(.system(size: size * 0.42, weight: .bold)).foregroundStyle(color)
        }.frame(width: size, height: size)
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
    }
}

/// − value + control in display type.
struct ValueStepper: View {
    @Binding var value: Double
    var step: Double = 1
    var range: ClosedRange<Double>
    var format: (Double) -> String = { String(Int($0)) }
    var label: String
    var compact = false
    @ScaledMetric(relativeTo: .largeTitle) private var compactValueWidth: CGFloat = 50
    var body: some View {
        HStack(spacing: compact ? 2 : 8) {
            Button { value = max(range.lowerBound, value - step) } label: {
                Text("−").font(Theme.display(24)).foregroundStyle(Theme.dim).frame(width: 44, height: 44).contentShape(Rectangle())
            }.accessibilityLabel("Decrease \(label)")
            Text(format(value)).font(Theme.display(compact ? 30 : 34)).foregroundStyle(Theme.paper)
                .lineLimit(1).minimumScaleFactor(0.6)
                .frame(width: compact ? compactValueWidth : nil)
                .frame(minWidth: compact ? nil : 56).padding(.horizontal, compact ? 0 : 6)
                .background(Theme.tile)
                .clipShape(RoundedRectangle(cornerRadius: 4))
                .accessibilityLabel("\(label) \(format(value))")
            Button { value = min(range.upperBound, value + step) } label: {
                Text("+").font(Theme.display(24)).foregroundStyle(Theme.paper).frame(width: 44, height: 44).contentShape(Rectangle())
            }.accessibilityLabel("Increase \(label)")
        }.buttonStyle(.plain)
    }
}

/// Shared 7-day strip tile (Today & Journal): day initial + today bar + logged check, type dot, or hollow rest ring.
struct WeekDayTile: View {
    let date: Date
    let kind: WorkoutKind?
    let highlighted: Bool
    let logged: Bool
    var isToday: Bool = false
    var bordered: Bool = true

    var body: some View {
        VStack(spacing: 6) {
            VStack(spacing: 3) {
                Text(date.formatted(.dateTime.weekday(.narrow)))
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(highlighted || isToday ? Theme.paper : Theme.muted)
                Rectangle()
                    .fill(isToday ? Theme.paper : Color.clear)
                    .frame(width: 12, height: 2)
            }
            if logged {
                Image(systemName: "checkmark")
                    .font(.system(size: 9, weight: .black))
                    .foregroundStyle(Theme.green)
                    .frame(width: 10, height: 10)
            } else if let kind {
                Circle()
                    .fill(Theme.color(for: kind))
                    .frame(width: 9, height: 9)
            } else {
                Circle()
                    .stroke(Theme.restRing, lineWidth: 1.5)
                    .frame(width: 9, height: 9)
            }
        }
        .padding(.vertical, bordered ? 8 : 6)
        .frame(maxWidth: .infinity, minHeight: bordered ? 54 : 44)
        .background(bordered ? (highlighted ? Theme.selectedTile : Theme.stage) : Color.clear)
        .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
        .overlay {
            if bordered {
                RoundedRectangle(cornerRadius: Theme.cardRadius)
                    .stroke(highlighted ? Theme.paper : Theme.border, lineWidth: highlighted ? 2 : 1.5)
            }
        }
        .contentShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
    }
}

/// Status chip: HAVE / NO / ADD?
struct Chip: View {
    let text: LocalizedStringKey
    var filled: Color? = nil
    var body: some View {
        Text(text).textCase(.uppercase).font(Theme.mono(11, bold: true)).tracking(1.1)
            .padding(.horizontal, 10).padding(.vertical, 5)
            .foregroundStyle(filled == nil ? Theme.dim : Theme.ink)
            .background {
                if let filled {
                    RoundedRectangle(cornerRadius: 4).fill(filled)
                } else {
                    RoundedRectangle(cornerRadius: 4).stroke(Theme.border, lineWidth: 1.5)
                }
            }
    }
}

struct Surface<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 12) { content }
            .padding(18).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.stage)
            .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5))
    }
}

func weightLabel(_ value: Double) -> String {
    value.truncatingRemainder(dividingBy: 1) == 0 ? String(Int(value)) : String(format: "%.1f", value)
}

private struct ViewportSizeKey: EnvironmentKey {
    static let defaultValue: CGSize = .zero
}

private struct HorizontalSafeArea: Equatable {
    var leading: CGFloat = 0
    var trailing: CGFloat = 0
}

private struct HorizontalSafeAreaKey: EnvironmentKey {
    static let defaultValue = HorizontalSafeArea()
}

private struct StageScaleOverrideKey: EnvironmentKey {
    static let defaultValue: CGFloat? = nil
}

private struct SelectsPlanRowsKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    var viewportSize: CGSize {
        get { self[ViewportSizeKey.self] }
        set { self[ViewportSizeKey.self] = newValue }
    }
    fileprivate var horizontalSafeArea: HorizontalSafeArea {
        get { self[HorizontalSafeAreaKey.self] }
        set { self[HorizontalSafeAreaKey.self] = newValue }
    }
    /// Short screens such as iPhone Duo's cover display (678 pt) and iPhone SE.
    var isShortScreen: Bool {
        viewportSize.height > 0 && viewportSize.height < 700
    }
    /// iPhone Duo's folded cover display reserves an asymmetric trailing safe-area column (`~84 pt`)
    /// for the top-right camera/status pillar; below the header, list items can safely use that gutter.
    fileprivate var hasDuoTrailingGutter: Bool {
        !isSplitLayout
            && viewportSize.width > 0
            && viewportSize.width < viewportSize.height
            && horizontalSafeArea.trailing >= 44
            && horizontalSafeArea.leading < 10
    }
    /// iPad-sized windows (iPad mini portrait is 744 pt wide; iPhone Duo's inner display is 699 pt).
    var isTabletWidth: Bool { viewportSize.width >= 740 }
    /// Wide landscape windows (open iPhone Duo, iPad landscape) put controls at the left and the 3D stage at the right.
    /// iPad portrait is wide too, but stays one column.
    var isSplitLayout: Bool { viewportSize.width >= 800 && viewportSize.width > viewportSize.height }
    /// 3D demos grow on tall iPad columns. Short windows and the split layout's stage rail keep their own height.
    var stageScale: CGFloat { stageScaleOverride ?? (isTabletWidth && !isShortScreen ? 1.6 : 1) }
    var stageScaleOverride: CGFloat? {
        get { self[StageScaleOverrideKey.self] }
        set { self[StageScaleOverrideKey.self] = newValue }
    }
    /// Plan rows select the move shown in the stage rail instead of expanding inline.
    var selectsPlanRows: Bool {
        get { self[SelectsPlanRowsKey.self] }
        set { self[SelectsPlanRowsKey.self] = newValue }
    }
}

private struct ReadableWidthModifier: ViewModifier {
    @Environment(\.isTabletWidth) private var isTabletWidth
    func body(content: Content) -> some View {
        content.frame(maxWidth: isTabletWidth ? 760 : 600, alignment: .leading).frame(maxWidth: .infinity)
    }
}

private struct ViewportMeasureModifier: ViewModifier {
    @State private var size: CGSize = .zero
    @State private var horizontalSafeArea = HorizontalSafeArea()
    func body(content: Content) -> some View {
        content
            .environment(\.viewportSize, size)
            .environment(\.horizontalSafeArea, horizontalSafeArea)
            .background {
                Color.clear
                    .onGeometryChange(for: CGSize.self) { $0.size } action: { size = $0 }
                    .ignoresSafeArea()
            }
            .background {
                Color.clear
                    .onGeometryChange(for: HorizontalSafeArea.self) {
                        HorizontalSafeArea(leading: $0.safeAreaInsets.leading, trailing: $0.safeAreaInsets.trailing)
                    } action: {
                        horizontalSafeArea = $0
                    }
                    .ignoresSafeArea(.keyboard)
            }
    }
}

/// On normal phones, iPad, and Accessibility text sizes, header and list scroll together as one column.
/// On iPhone Duo's folded cover display, the header stays left of the top-right status/camera pillar
/// while the scrollable list below it (and optional bottom CTA) extends into the trailing gutter,
/// clipped cleanly beneath the header so scrolled rows never slide behind the camera or status icons.
struct DuoListLayout<Header: View, ListContent: View, Footer: View>: View {
    @Environment(\.hasDuoTrailingGutter) private var hasDuoTrailingGutter
    @Environment(\.horizontalSafeArea) private var horizontalSafeArea
    @Environment(\.dynamicTypeSize) private var typeSize
    let inset: CGFloat
    var scrollDismissesKeyboard = false
    @ViewBuilder let header: () -> Header
    @ViewBuilder let list: () -> ListContent
    @ViewBuilder let footer: () -> Footer

    private var useGutter: Bool { hasDuoTrailingGutter && !typeSize.isAccessibilitySize }

    var body: some View {
        if useGutter {
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 0) {
                    header()
                }
                .padding(.horizontal, inset)
                .readableWidth()
                .padding(.trailing, horizontalSafeArea.trailing)

                scrollColumn { list() }
                footer()
            }
            .ignoresSafeArea(.container, edges: .trailing)
        } else {
            VStack(spacing: 0) {
                scrollColumn {
                    header()
                    list()
                }
                footer()
            }
        }
    }

    private func scrollColumn<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                content()
            }
            .padding(.horizontal, inset)
            .readableWidth()
        }
        .scrollDismissesKeyboard(scrollDismissesKeyboard ? .interactively : .automatic)
        .clipped()
    }
}

extension DuoListLayout where Footer == EmptyView {
    init(inset: CGFloat, scrollDismissesKeyboard: Bool = false,
         @ViewBuilder header: @escaping () -> Header,
         @ViewBuilder list: @escaping () -> ListContent) {
        self.init(inset: inset, scrollDismissesKeyboard: scrollDismissesKeyboard,
                  header: header, list: list) { EmptyView() }
    }
}

extension View {
    func nightBoardScreen() -> some View {
        self.background(Theme.ink.ignoresSafeArea()).foregroundStyle(Theme.paper)
    }
    func measureViewport() -> some View {
        modifier(ViewportMeasureModifier())
    }
    /// Caps the content column on wide screens (iPad, foldables) and keeps it centered.
    func readableWidth() -> some View {
        modifier(ReadableWidthModifier())
    }
}

extension View {
    /// Fades the scrolling content into a bar pinned below it.
    func bottomFade(_ color: Color = Theme.ink) -> some View {
        overlay(alignment: .top) {
            LinearGradient(colors: [color.opacity(0), color], startPoint: .top, endPoint: .bottom)
                .frame(height: 16)
                .offset(y: -16)
                .allowsHitTesting(false)
        }
    }
}
