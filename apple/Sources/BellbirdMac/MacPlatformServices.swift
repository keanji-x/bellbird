#if os(macOS)
import AppKit
import BellbirdCore
import BellbirdUI
import Foundation
import UniformTypeIdentifiers

private final class DroppedUrlCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var urls: [URL] = []
    func append(_ url: URL) { lock.withLock { urls.append(url) } }
    func snapshot() -> [URL] { lock.withLock { urls } }
}

@MainActor
enum MacPlatformServices {
    static func envValue(_ key: String) -> String? {
        let raw = ProcessInfo.processInfo.environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (raw?.isEmpty == false) ? raw : nil
    }

    static func defaultDataDirectory() -> URL {
        if let raw = envValue("BELLBIRD_DATA_DIR") {
            return URL(fileURLWithPath: (raw as NSString).expandingTildeInPath, isDirectory: true)
        }
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport.appendingPathComponent("Bellbird", isDirectory: true)
    }

    static func pickLocalModelDirectory() -> URL? {
        let panel = makeOpenPanel(title: "选择本地模型目录", prompt: "挂载", chooseDirs: true)
        return panel.runModal() == .OK ? panel.url : nil
    }

    static func pickBbpackFile() -> URL? {
        let panel = makeOpenPanel(title: "选择 .bbpack 模型包", prompt: "导入", chooseDirs: false)
        if let bbType = UTType(filenameExtension: "bbpack", conformingTo: .data) {
            panel.allowedContentTypes = [bbType]
        }
        return panel.runModal() == .OK ? panel.url : nil
    }

    static func promptTrustedPublicKeyHex(defaultHex: String? = nil) -> String? {
        if let envKey = envValue("BELLBIRD_BBPACK_PUBKEY"), isLowerHex64(envKey) {
            return envKey
        }
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "输入 Ed25519 信任公钥"
        alert.informativeText = "导入 .bbpack 前需验证签名。请输入 64 位小写十六进制公钥，取消或无效格式将中止导入。"
        alert.addButton(withTitle: "导入")
        alert.addButton(withTitle: "取消")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 390, height: 24))
        field.placeholderString = "64 位小写十六进制 Ed25519 公钥"
        if let defaultHex, !defaultHex.isEmpty { field.stringValue = defaultHex }
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        guard alert.runModal() == .alertFirstButtonReturn else { return nil }
        let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        return isLowerHex64(value) ? value : nil
    }

    static func importBbpackWithPrompt(at url: URL, into viewModel: RadioViewModel) {
        guard let pubHex = promptTrustedPublicKeyHex() else {
            viewModel.statusMessage = "已取消或公钥格式无效（需 64 位小写十六进制）"
            return
        }
        viewModel.importBbpack(at: url, trustedPublicKeyHex: pubHex)
    }

    static func revealInFinder(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    static func handleDropProviders(_ providers: [NSItemProvider], into viewModel: RadioViewModel) -> Bool {
        let matching = providers.filter { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }
        guard !matching.isEmpty else { return false }
        let group = DispatchGroup()
        let collector = DroppedUrlCollector()
        for provider in matching {
            group.enter()
            provider.loadDataRepresentation(forTypeIdentifier: UTType.fileURL.identifier) { data, _ in
                defer { group.leave() }
                if let data, let url = URL(dataRepresentation: data, relativeTo: nil, isAbsolute: true), url.isFileURL {
                    collector.append(url.standardizedFileURL)
                }
            }
        }
        group.notify(queue: .main) {
            let urls = collector.snapshot()
            Task { @MainActor in handleDroppedUrls(urls, into: viewModel) }
        }
        return true
    }

    static func handleDroppedUrls(_ urls: [URL], into viewModel: RadioViewModel) {
        var handled = false
        for raw in urls where raw.isFileURL {
            let url = raw.standardizedFileURL
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else { continue }
            if isDir.boolValue {
                viewModel.importLocalModelDirectory(at: url)
                handled = true
            } else if url.pathExtension.lowercased() == "bbpack" {
                importBbpackWithPrompt(at: url, into: viewModel)
                handled = true
            }
        }
        if !handled { viewModel.statusMessage = "请拖放本地模型目录或 .bbpack 文件" }
    }

    static func installSpacebarMonitor(handler: @escaping @MainActor @Sendable () -> Void) -> Any? {
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            guard event.keyCode == 49, flags.isEmpty else { return event }
            let consumed = MainActor.assumeIsolated { () -> Bool in
                guard NSApp.modalWindow == nil, event.window?.attachedSheet == nil,
                      !(event.window?.firstResponder is NSText) else { return false }
                handler()
                return true
            }
            return consumed ? nil : event
        }
    }

    private static func makeOpenPanel(title: String, prompt: String, chooseDirs: Bool) -> NSOpenPanel {
        let panel = NSOpenPanel()
        panel.title = title
        panel.prompt = prompt
        panel.canChooseDirectories = chooseDirs
        panel.canChooseFiles = !chooseDirs
        panel.allowsMultipleSelection = false
        panel.resolvesAliases = true
        return panel
    }

    private static func isLowerHex64(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy { (0x30...0x39).contains($0) || (0x61...0x66).contains($0) }
    }
}
#endif
