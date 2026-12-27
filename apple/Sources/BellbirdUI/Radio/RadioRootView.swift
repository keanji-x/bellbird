import SwiftUI

/// Platform-injected callbacks keeping `BellbirdUI` free of AppKit / UIKit imports.
public struct RadioPlatformActions: Sendable {
    public let onPickLocalModelDirectory: (@MainActor @Sendable () -> Void)?
    public let onPickBbpackFile: (@MainActor @Sendable () -> Void)?
    public let onRevealWavFile: (@MainActor @Sendable (URL) -> Void)?
    public init(onPickLocalModelDirectory: (@MainActor @Sendable () -> Void)? = nil, onPickBbpackFile: (@MainActor @Sendable () -> Void)? = nil, onRevealWavFile: (@MainActor @Sendable (URL) -> Void)? = nil) {
        (self.onPickLocalModelDirectory, self.onPickBbpackFile, self.onRevealWavFile) = (onPickLocalModelDirectory, onPickBbpackFile, onRevealWavFile)
    }
}

/// Top-level cross-platform Infinity FM view hosting the stage, Morandi wash, and sheets.
public struct RadioRootView: View {
    @Bindable public var viewModel: RadioViewModel
    public let actions: RadioPlatformActions
    public init(viewModel: RadioViewModel, actions: RadioPlatformActions = RadioPlatformActions()) { (self.viewModel, self.actions) = (viewModel, actions) }

    public var body: some View {
        let p = viewModel.palette
        ZStack(alignment: .top) {
            p.backgroundGradient.ignoresSafeArea().animation(.easeInOut(duration: 0.45), value: p.paletteIndex)
            RadioStageView(viewModel: viewModel)
            if let message = viewModel.errorMessage ?? viewModel.statusMessage {
                let isErr = viewModel.errorMessage != nil
                Text(message)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(isErr ? p.danger : p.ink)
                    .padding(.horizontal, 14).padding(.vertical, 6)
                    .background(p.sheetBackground.opacity(0.92))
                    .overlay(Rectangle().strokeBorder(isErr ? p.danger.opacity(0.5) : p.hairline, lineWidth: BraunMetrics.hairlineWidth))
                    .padding(.top, 10)
                    .onTapGesture { (viewModel.errorMessage, viewModel.statusMessage) = (nil, nil) }
            }
        }
        .preferredColorScheme(p.preferredColorScheme)
        .sheet(item: $viewModel.activeSheet) { route in
            switch route {
            case .tune: StationTuneSheet(viewModel: viewModel)
            case .lyrics: LyricsSheet(viewModel: viewModel)
            case .library: LibrarySheet(viewModel: viewModel, onRevealFile: actions.onRevealWavFile)
            case .modelSetup: ModelSetupSheet(viewModel: viewModel, onPickLocalDirectory: actions.onPickLocalModelDirectory, onPickBbpack: actions.onPickBbpackFile)
            }
        }
    }
}
