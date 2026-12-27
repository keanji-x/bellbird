#if os(macOS)
import AppKit
import BellbirdCore
import BellbirdUI
import Combine
import Foundation
import SwiftUI
import UniformTypeIdentifiers

private struct SmokeCheckReport: Encodable {
    let ok: Bool
    let nativeBridgeLinked: Bool
    let modality: UInt8
    let installedPacks: Int
    let activePackId: String?
}

private var isNativeBridgeLinked: Bool {
    #if BELLBIRD_HAS_NATIVE_BRIDGE
    true
    #else
    false
    #endif
}

@main
@MainActor
enum BellbirdMacEntry {
    static func main() {
        if CommandLine.arguments.contains("--smoke-check") {
            do {
                try runSmokeCheck()
            } catch {
                FileHandle.standardError.write(Data("smoke-check failed: \(error)\n".utf8))
                exit(1)
            }
            return
        }
        BellbirdMacApp.main()
    }

    private static func runSmokeCheck() throws {
        let engine = BellbirdEngineClient()
        let useTemp = MacPlatformServices.envValue("BELLBIRD_DATA_DIR") == nil
        let dataDir = useTemp
            ? FileManager.default.temporaryDirectory.appendingPathComponent("bellbird-smoke-\(UUID().uuidString.lowercased())", isDirectory: true)
            : MacPlatformServices.defaultDataDirectory()
        defer { if useTemp { try? FileManager.default.removeItem(at: dataDir) } }
        _ = try AppleTrackStore(rootDirectory: dataDir.appendingPathComponent("tracks", isDirectory: true))
        let modelStore = try AppleModelStore(modelsRoot: dataDir.appendingPathComponent("models", isDirectory: true))
        if let modelDir = MacPlatformServices.envValue("BELLBIRD_MODEL_DIR") {
            try modelStore.registerLocalDirectory(at: URL(fileURLWithPath: (modelDir as NSString).expandingTildeInPath, isDirectory: true))
        }
        let report = SmokeCheckReport(ok: true, nativeBridgeLinked: isNativeBridgeLinked, modality: engine.modelModality(), installedPacks: modelStore.installedPacks().count, activePackId: modelStore.activePack()?.id)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        print(String(decoding: try encoder.encode(report), as: UTF8.self))
    }
}

final class BellbirdAppDelegate: NSObject, NSApplicationDelegate {
    var onSpacebar: (@MainActor @Sendable () -> Bool)?
    private var spaceMonitor: Any?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        spaceMonitor = MacPlatformServices.installSpacebarMonitor { [weak self] in
            self?.onSpacebar?() ?? false
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        onSpacebar = nil
        if let spaceMonitor { NSEvent.removeMonitor(spaceMonitor) }
        spaceMonitor = nil
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct BellbirdMacApp: App {
    @NSApplicationDelegateAdaptor(BellbirdAppDelegate.self) private var appDelegate
    private let engine: BellbirdEngineClient
    private let viewModel: RadioViewModel?
    private let startupError: String?

    private static func startupLanguage() -> ResolvedAppLanguage {
        AppLanguagePreference.resolve(
            preference: AppLanguagePreference.loadFromDefaults(),
            systemLocaleIdentifier: Locale.current.identifier
        )
    }

    init() {
        let client = BellbirdEngineClient()
        self.engine = client
        let dataDir = MacPlatformServices.defaultDataDirectory()
        do {
            let trackStore = try AppleTrackStore(rootDirectory: dataDir.appendingPathComponent("tracks", isDirectory: true))
            let modelStore = try AppleModelStore(modelsRoot: dataDir.appendingPathComponent("models", isDirectory: true))
            let sysLang = Self.startupLanguage()
            let zh = sysLang == .chinese
            var modelError: String?
            if modelStore.activePack() == nil, let modelDir = MacPlatformServices.envValue("BELLBIRD_MODEL_DIR") {
                do {
                    try modelStore.registerLocalDirectory(at: URL(fileURLWithPath: (modelDir as NSString).expandingTildeInPath, isDirectory: true))
                } catch {
                    modelError = RadioViewModel.friendlyModelError(error, fallback: zh ? "挂载模型目录失败" : "Couldn’t mount model directory", language: sysLang)
                }
            }
            let vm = RadioViewModel(realEngine: client, trackStore: trackStore, modelStore: modelStore)
            if !isNativeBridgeLinked && !vm.isDemoMode { vm.toggleDemoMode() }
            vm.errorMessage = modelError
            let level = AppleThermalLevel(processInfoState: ProcessInfo.processInfo.thermalState)
            vm.thermalLevel = level
            client.notifyThermalStatus(level)
            self.viewModel = vm
            self.startupError = nil
        } catch {
            let zh = Self.startupLanguage() == .chinese
            self.viewModel = nil
            self.startupError = zh ? "启动失败，请检查本地存储权限后重试" : "Startup failed. Check local storage permissions and try again."
        }
    }

    var body: some Scene {
        let sysZh = Self.startupLanguage() == .chinese
        WindowGroup("Bellbird · Infinity FM") {
            if let viewModel {
                BellbirdMacWindowContent(viewModel: viewModel, engine: engine, appDelegate: appDelegate)
            } else {
                Text(startupError ?? (sysZh ? "初始化失败" : "Initialization failed")).font(.system(size: 13)).padding(24).frame(minWidth: 380, minHeight: 240)
            }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 440, height: 760)
        .commands { BellbirdCommands(viewModel: viewModel) }
    }
}

private struct BellbirdMacWindowContent: View {
    let viewModel: RadioViewModel
    let engine: BellbirdEngineClient
    let appDelegate: BellbirdAppDelegate
    @State private var isDropTargeted = false

    var body: some View {
        let actions = RadioPlatformActions(
            onPickLocalModelDirectory: {
                if let url = MacPlatformServices.pickLocalModelDirectory(isChinese: viewModel.resolvedLanguage == .chinese) { viewModel.importLocalModelDirectory(at: url) }
            },
            onPickBbpackFile: {
                if let url = MacPlatformServices.pickBbpackFile(isChinese: viewModel.resolvedLanguage == .chinese) { MacPlatformServices.importBbpackWithPrompt(at: url, into: viewModel) }
            },
            onRevealWavFile: { url in MacPlatformServices.revealInFinder(url) }
        )
        RadioRootView(viewModel: viewModel, actions: actions, topSafeInset: 28)
            .frame(minWidth: 340, minHeight: 164)
            .overlay {
                if isDropTargeted {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(viewModel.palette.accent.opacity(0.75), style: StrokeStyle(lineWidth: 1.5, dash: [6, 4]))
                        .padding(8)
                        .allowsHitTesting(false)
                }
            }
            .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { MacPlatformServices.handleDropProviders($0, into: viewModel) }
            .onAppear {
                appDelegate.onSpacebar = { [weak viewModel] in
                    guard let viewModel, viewModel.routeStack.isEmpty, !viewModel.isBootstrappingModel else { return false }
                    viewModel.togglePlayPause()
                    return true
                }
                syncThermalState()
            }
            .onReceive(NotificationCenter.default.publisher(for: ProcessInfo.thermalStateDidChangeNotification).receive(on: DispatchQueue.main)) { _ in
                syncThermalState()
            }
    }

    private func syncThermalState() {
        let level = AppleThermalLevel(processInfoState: ProcessInfo.processInfo.thermalState)
        viewModel.thermalLevel = level
        engine.notifyThermalStatus(level)
    }
}

private struct BellbirdCommands: Commands {
    let viewModel: RadioViewModel?

    var body: some Commands {
        let fallbackLang = AppLanguagePreference.resolve(
            preference: AppLanguagePreference.loadFromDefaults(),
            systemLocaleIdentifier: Locale.current.identifier
        )
        let s = viewModel?.strings ?? .forLanguage(fallbackLang)
        CommandGroup(replacing: .newItem) {
            Button(s.menuMountModelDir) {
                if let vm = viewModel, let url = MacPlatformServices.pickLocalModelDirectory(isChinese: vm.resolvedLanguage == .chinese) { vm.importLocalModelDirectory(at: url) }
            }.keyboardShortcut("o", modifiers: .command).disabled(viewModel == nil)
            Button(s.menuImportBbpack) {
                if let vm = viewModel, let url = MacPlatformServices.pickBbpackFile(isChinese: vm.resolvedLanguage == .chinese) { MacPlatformServices.importBbpackWithPrompt(at: url, into: vm) }
            }.keyboardShortcut("o", modifiers: [.command, .shift]).disabled(viewModel == nil)
            Button(s.menuModelSettings) { viewModel?.navigate(to: .modelSetup) }
                .keyboardShortcut(",", modifiers: .command).disabled(viewModel == nil)
            Divider()
            Menu(s.language) {
                ForEach(AppLanguagePreference.allCases, id: \.self) { pref in
                    Button {
                        viewModel?.languagePreference = pref
                    } label: {
                        if viewModel?.languagePreference == pref {
                            Label(pref.label(in: s), systemImage: "checkmark")
                        } else {
                            Text(pref.label(in: s))
                        }
                    }
                }
            }.disabled(viewModel == nil)
        }
        CommandMenu(s.menuPlayback) {
            Button(s.menuPlayPause) { viewModel?.togglePlayPause() }.keyboardShortcut("p", modifiers: .command).disabled(viewModel == nil)
            Button(s.prevTrack) { viewModel?.previousTrack() }.keyboardShortcut(.leftArrow, modifiers: .command).disabled(viewModel == nil)
            Button(s.nextTrack) { viewModel?.nextTrack() }.keyboardShortcut(.rightArrow, modifiers: .command).disabled(viewModel == nil)
            Divider()
            let onStage = viewModel?.routeStack.isEmpty == true && viewModel?.isBootstrappingModel == false
            Button(s.menuPrevStation) { viewModel?.tunePreviousStation() }.keyboardShortcut(.leftArrow, modifiers: .option).disabled(!onStage)
            Button(s.menuNextStation) { viewModel?.tuneNextStation() }.keyboardShortcut(.rightArrow, modifiers: .option).disabled(!onStage)
            Divider()
            Button(s.menuToggleFavorite) { viewModel?.requestToggleFavoriteCurrent() }.keyboardShortcut("l", modifiers: .command).disabled(viewModel == nil)
        }
    }
}
#else
@main
struct BellbirdMacStub {
    static func main() {}
}
#endif
