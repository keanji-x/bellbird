import Foundation
import SwiftUI

public enum LyricSectionKind: String, CaseIterable, Codable, Hashable, Sendable {
    case intro, verse, preChorus, chorus, bridge, outro, instrumental
    public var wireTag: String { self == .preChorus ? "pre-chorus" : rawValue }
    public var isVocal: Bool { self != .instrumental }
    public var displayName: String { localizedName(in: .chinese) }
    public static func fromTag(_ raw: String) -> LyricSectionKind? {
        let key = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if key == "prechorus" || key == "pre_chorus" { return .preChorus }
        return allCases.first { $0.wireTag == key }
    }
}

public struct LyricBlock: Equatable, Hashable, Sendable, Identifiable {
    public let id: UUID
    public var kind: LyricSectionKind
    public var text: String
    public init(id: UUID = UUID(), kind: LyricSectionKind, text: String = "") {
        (self.id, self.kind, self.text) = (id, kind, text)
    }
}

public func stripOuterGuillemets(_ raw: String) -> String {
    var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    while value.count >= 2 && value.hasPrefix("《") && value.hasSuffix("》") {
        value = String(value.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    return value
}

public func parseLyricsToBlocks(_ raw: String) -> [LyricBlock] {
    let norm = raw.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
    var expanded = ""
    var idx = norm.startIndex
    while idx < norm.endIndex {
        if norm[idx] == "[", let close = norm[idx...].firstIndex(of: "]"),
           let kind = LyricSectionKind.fromTag(String(norm[norm.index(after: idx)..<close])) {
            expanded += "\n[\(kind.wireTag)]\n"
            idx = norm.index(after: close)
            continue
        }
        expanded.append(norm[idx])
        idx = norm.index(after: idx)
    }
    let trimmedAll = expanded.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmedAll.isEmpty else { return [] }
    var blocks: [LyricBlock] = []
    var current: LyricSectionKind = .verse
    var buffer: [String] = []
    var explicitOpen = false
    func flush() {
        let body = buffer.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        buffer.removeAll()
        if !body.isEmpty { blocks.append(LyricBlock(kind: current, text: body)) } else if explicitOpen && current == .intro { blocks.append(LyricBlock(kind: .intro)) }
        explicitOpen = false
    }
    for line in trimmedAll.components(separatedBy: "\n") {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix("["), t.hasSuffix("]"), let kind = LyricSectionKind.fromTag(String(t.dropFirst().dropLast())) {
            flush()
            if kind == .instrumental {
                blocks.append(LyricBlock(kind: .instrumental))
                current = .verse
            } else {
                (current, explicitOpen) = (kind, true)
            }
        } else if t.isEmpty {
            if !buffer.isEmpty { flush() }
            if !explicitOpen { current = .verse }
        } else { buffer.append(line) }
    }
    flush()
    return blocks
}

public func compileBlocksToLyrics(_ blocks: [LyricBlock]) -> String {
    blocks.compactMap { block -> String? in
        if block.kind == .instrumental { return "[instrumental]" }
        let body = block.text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        if body.isEmpty { return block.kind == .intro ? "[intro]" : nil }
        return "[\(block.kind.wireTag)]\n\(body)"
    }.joined(separator: "\n\n")
}

public struct BraunScriptStageView: View {
    public let title: String?
    public let takeIndex: Int?
    public let isLocked: Bool?
    public let onToggleLock: (() -> Void)?
    public let prevLines, heroLines, nextLines: [String]
    public let prevStanzaBreaks, nextStanzaBreaks: Set<Int>
    public let activeScrollToken: Int
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @State private var userHoldingScroll = false
    @State private var resumeTask: Task<Void, Never>?

    public init(
        title: String? = nil, takeIndex: Int? = nil, isLocked: Bool? = nil, onToggleLock: (() -> Void)? = nil,
        prevLines: [String] = [], heroLines: [String] = [], nextLines: [String] = [],
        prevStanzaBreaks: Set<Int> = [], nextStanzaBreaks: Set<Int> = [], activeScrollToken: Int = 0
    ) {
        (self.title, self.takeIndex, self.isLocked, self.onToggleLock) = (title, takeIndex, isLocked, onToggleLock)
        (self.prevLines, self.heroLines, self.nextLines) = (prevLines, heroLines, nextLines)
        (self.prevStanzaBreaks, self.nextStanzaBreaks, self.activeScrollToken) = (prevStanzaBreaks, nextStanzaBreaks, activeScrollToken)
    }

    /// Balances space-separated lyric lines onto two even rows to eliminate orphan trailing words.
    public nonisolated static func balancedLines(for text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\n") else { return trimmed }
        let words = trimmed.split(whereSeparator: { $0.isWhitespace })
        guard words.count >= 3 else { return trimmed }
        var bestSplit = 1
        var bestDiff = Int.max
        for split in 1..<words.count {
            let left = words[..<split].reduce(0) { $0 + $1.count } + max(0, split - 1)
            let right = words[split...].reduce(0) { $0 + $1.count } + max(0, words.count - split - 1)
            let diff = abs(left - right)
            if diff < bestDiff || (diff == bestDiff && left >= right) {
                bestDiff = diff
                bestSplit = split
            }
        }
        return words[..<bestSplit].joined(separator: " ") + "\n" + words[bestSplit...].joined(separator: " ")
    }

    @ViewBuilder
    private func heroLineView(_ line: String, isPrimary: Bool) -> some View {
        let baseSize: CGFloat = isPrimary ? 26 : 22
        let weight: Font.Weight = isPrimary ? .bold : .semibold
        let tracking: CGFloat = isPrimary ? -0.3 : -0.15
        let color = isPrimary ? pal.ink : pal.ink.opacity(0.88)
        if isPrimary && line.contains(where: { $0.isWhitespace }) {
            ViewThatFits(in: .horizontal) {
                Text(line)
                    .font(.system(size: 26, weight: weight))
                    .tracking(tracking)
                    .foregroundStyle(color)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                Text(line)
                    .font(.system(size: 24, weight: weight))
                    .tracking(tracking)
                    .foregroundStyle(color)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                Text(Self.balancedLines(for: line))
                    .font(.system(size: 24, weight: weight))
                    .tracking(tracking)
                    .lineSpacing(7)
                    .foregroundStyle(color)
                    .multilineTextAlignment(.leading)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            Text(line)
                .font(.system(size: baseSize, weight: weight))
                .tracking(tracking)
                .lineSpacing(isPrimary ? 8 : 7)
                .foregroundStyle(color)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    public var body: some View {
        let cleanTitle = stripOuterGuillemets(title ?? "")
        ScrollViewReader { proxy in
            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: 0) {
                    if !cleanTitle.isEmpty || takeIndex != nil || isLocked != nil { headerRow(cleanTitle).padding(.bottom, 14) }
                    contextSection(prevLines, breaks: prevStanzaBreaks, activeLast: true)
                    if !prevLines.isEmpty { Spacer().frame(height: 12) }
                    ForEach(Array(heroLines.enumerated()), id: \.offset) { i, line in
                        if i > 0 { Spacer().frame(height: 6) }
                        heroLineView(line, isPrimary: i == 0)
                            .id(i == 0 ? "activeHero" : "hero-\(i)")
                    }
                    if !nextLines.isEmpty { Spacer().frame(height: 14) }
                    contextSection(nextLines, breaks: nextStanzaBreaks, activeLast: false)
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 16)
            }
            .braunSoftScrollEdge(.vertical)
            .simultaneousGesture(DragGesture(minimumDistance: 6).onChanged { _ in
                userHoldingScroll = true
                resumeTask?.cancel()
                resumeTask = Task { @MainActor in
                    try? await Task.sleep(for: .seconds(4))
                    if !Task.isCancelled { userHoldingScroll = false }
                }
            })
            .onChange(of: activeScrollToken) {
                guard !userHoldingScroll, !heroLines.isEmpty else { return }
                withAnimation(.easeInOut(duration: 0.35)) { proxy.scrollTo("activeHero", anchor: .center) }
            }
            .onDisappear { resumeTask?.cancel() }
        }
    }

    @ViewBuilder
    private func contextSection(_ lines: [String], breaks: Set<Int>, activeLast: Bool) -> some View {
        ForEach(Array(lines.enumerated()), id: \.offset) { i, line in
            if i > 0 { Spacer().frame(height: breaks.contains(i) ? 16 : 8) }
            let alpha = activeLast ? (i == lines.count - 1 ? 0.78 : 0.70) : (i == 0 ? 0.74 : 0.66)
            Text(line).font(.system(size: !activeLast && i > 0 ? 13.5 : 14.5)).lineSpacing(6).foregroundStyle(pal.ink.opacity(alpha)).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func headerRow(_ cleanTitle: String) -> some View {
        HStack(spacing: 8) {
            Circle().fill(pal.accent).frame(width: 5, height: 5)
            if !cleanTitle.isEmpty { Text(cleanTitle).font(.system(size: 12.5, weight: .medium)).foregroundStyle(pal.inkSecondary).lineLimit(1) }
            if let takeIndex { Text("#\(takeIndex)").font(.system(size: 12, weight: .medium)).monospacedDigit().foregroundStyle(pal.iconMuted) }
            Spacer(minLength: 8)
            if let isLocked {
                Button { onToggleLock?() } label: {
                    BraunIcon(isLocked ? .lock : .lockOpen, size: 16, color: isLocked ? pal.accent : pal.iconMuted).frame(width: 32, height: 32).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(isLocked ? s.lyricsLockedLabel : s.lyricsUnlockedLabel)
            }
        }
    }
}
