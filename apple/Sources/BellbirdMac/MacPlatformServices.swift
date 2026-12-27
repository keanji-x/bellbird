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

    static func pickLocalModelDirectory(isChinese: Bool = false) -> URL? {
        let panel = makeOpenPanel(title: isChinese ? "选择本地模型目录" : "Choose Local Model Directory", prompt: isChinese ? "挂载" : "Mount", chooseDirs: true)
        return panel.runModal() == .OK ? panel.url : nil
    }

    static func pickBbpackFile(isChinese: Bool = false) -> URL? {
        let panel = makeOpenPanel(title: isChinese ? "选择 .bbpack 模型包" : "Choose .bbpack Model Pack", prompt: isChinese ? "导入" : "Import", chooseDirs: false)
        if let bbType = UTType(filenameExtension: "bbpack", conformingTo: .data) {
            panel.allowedContentTypes = [bbType]
        }
        return panel.runModal() == .OK ? panel.url : nil
    }

    static func promptTrustedPublicKeyHex(defaultHex: String? = nil, isChinese: Bool = false) -> String? {
        if let envKey = envValue("BELLBIRD_BBPACK_PUBKEY"), isLowerHex64(envKey) {
            return envKey
        }
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = isChinese ? "输入 Ed25519 信任公钥" : "Enter Trusted Ed25519 Public Key"
        alert.informativeText = isChinese
            ? "导入 .bbpack 前需验证签名。请输入 64 位小写十六进制公钥，取消或无效格式将中止导入。"
            : "Signature verification is required before importing a .bbpack file. Enter a 64-character lowercase hex public key."
        alert.addButton(withTitle: isChinese ? "导入" : "Import")
        alert.addButton(withTitle: isChinese ? "取消" : "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 390, height: 24))
        field.placeholderString = isChinese ? "64 位小写十六进制 Ed25519 公钥" : "64-character lowercase hex Ed25519 key"
        if let defaultHex, !defaultHex.isEmpty { field.stringValue = defaultHex }
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        guard alert.runModal() == .alertFirstButtonReturn else { return nil }
        let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        return isLowerHex64(value) ? value : nil
    }

    static func importBbpackWithPrompt(at url: URL, into viewModel: RadioViewModel) {
        let zh = viewModel.resolvedLanguage == .chinese
        guard let pubHex = promptTrustedPublicKeyHex(isChinese: zh) else {
            viewModel.statusMessage = zh ? "已取消或公钥格式无效（需 64 位小写十六进制）" : "Cancelled or invalid key format (64 lowercase hex chars required)"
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
        if !handled {
            let zh = viewModel.resolvedLanguage == .chinese
            viewModel.statusMessage = zh ? "请拖放本地模型目录或 .bbpack 文件" : "Drop a local model directory or .bbpack file"
        }
    }

    static func installSpacebarMonitor(handler: @escaping @MainActor @Sendable () -> Bool) -> Any? {
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            guard event.keyCode == 49, !event.isARepeat, flags.isEmpty else { return event }
            let consumed = MainActor.assumeIsolated { () -> Bool in
                guard NSApp.modalWindow == nil, event.window?.attachedSheet == nil,
                      !(event.window?.firstResponder is NSText) else { return false }
                return handler()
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
