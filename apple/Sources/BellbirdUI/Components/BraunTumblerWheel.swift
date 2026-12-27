import SwiftUI

/// Pure index math shared by `BraunTumblerWheel` and unit tests.
public enum BraunTumblerMath {
    public nonisolated static func steppedIndex(current: Int, delta: Int, count: Int) -> Int {
        guard count > 0 else { return 0 }
        let clampedCurrent = min(count - 1, max(0, current))
        return min(count - 1, max(0, clampedCurrent + delta))
    }

    public nonisolated static func wrappedIndex(current: Int, delta: Int, count: Int) -> Int {
        guard count > 0 else { return 0 }
        let raw = (current % count + delta % count) % count
        return raw >= 0 ? raw : raw + count
    }
}

private struct WheelSlot<T: Hashable & Sendable>: Hashable {
    let cycle: Int
    let item: T
}

/// Native SwiftUI 6 vertical snap-wheel with a centered Liquid Glass refraction window.
/// Uses `scrollTargetBehavior(.viewAligned)` and `scrollPosition(id:anchor:)` for
/// smooth trackpad/touch inertia and zero idle CPU cost.
public struct BraunTumblerWheel<Item: Hashable & Sendable, RowContent: View>: View {
    public let items: [Item]
    @Binding public var selection: Item
    public let rowHeight: CGFloat
    public let visibleRows: Int
    public let wrapAround: Bool
    public let semanticLabel: String
    public let valueLabel: (Item) -> String
    private let row: (Item, Bool) -> RowContent

    @Environment(\.braunSelectionHaptic) private var selectionHaptic
    @State private var scrolledSlot: WheelSlot<Item>?
    @State private var scrollPhase: ScrollPhase = .idle
    @State private var programmaticTarget: Item?
    @State private var hapticCount = 0

    private static var cycleCount: Int { 5 }
    private static var centerCycle: Int { 2 }

    public init(
        items: [Item],
        selection: Binding<Item>,
        rowHeight: CGFloat = 44,
        visibleRows: Int = 3,
        wrapAround: Bool = false,
        semanticLabel: String,
        valueLabel: @escaping (Item) -> String,
        @ViewBuilder row: @escaping (Item, Bool) -> RowContent
    ) {
        self.items = items
        self._selection = selection
        self.rowHeight = max(32, rowHeight)
        self.visibleRows = max(3, visibleRows % 2 == 1 ? visibleRows : visibleRows + 1)
        self.wrapAround = wrapAround
        self.semanticLabel = semanticLabel
        self.valueLabel = valueLabel
        self.row = row
    }

    private var isWrapping: Bool {
        wrapAround && items.count >= 3
    }

    private var anchorCycle: Int {
        isWrapping ? Self.centerCycle : 0
    }

    private var slots: [WheelSlot<Item>] {
        if isWrapping {
            return (0..<Self.cycleCount).flatMap { cycle in
                items.map { WheelSlot(cycle: cycle, item: $0) }
            }
        }
        return items.map { WheelSlot(cycle: 0, item: $0) }
    }

    private var isUserScrolling: Bool {
        scrollPhase == .interacting || scrollPhase == .decelerating
    }

    private func anchorSlot(for item: Item) -> WheelSlot<Item> {
        WheelSlot(cycle: anchorCycle, item: item)
    }

    private func snapSilently(to slot: WheelSlot<Item>) {
        var transaction = Transaction(animation: nil)
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            scrolledSlot = slot
        }
    }

    private func emitUserSelectionHaptic() {
        hapticCount &+= 1
        selectionHaptic?()
    }

    private var totalHeight: CGFloat {
        rowHeight * CGFloat(visibleRows)
    }

    private var verticalInset: CGFloat {
        rowHeight * CGFloat(visibleRows - 1) / 2
    }

    public var body: some View {
        let activeSlots = slots
        ZStack {
            Color.clear
                .frame(maxWidth: .infinity)
                .frame(height: rowHeight)
                .braunGlassSurface(cornerRadius: 12, interactive: false)
                .allowsHitTesting(false)

            ScrollView(.vertical, showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    ForEach(activeSlots, id: \.self) { slot in
                        let isSelected = scrolledSlot.map { $0 == slot } ?? (slot.cycle == anchorCycle && slot.item == selection)
                        Button {
                            guard !isSelected else { return }
                            programmaticTarget = slot.item
                            selection = slot.item
                            emitUserSelectionHaptic()
                            withAnimation(.spring(duration: 0.28, bounce: 0.08)) {
                                scrolledSlot = slot
                            }
                        } label: {
                            row(slot.item, isSelected)
                                .opacity(isSelected ? 1.0 : 0.62)
                                .animation(.easeOut(duration: 0.14), value: isSelected)
                                .frame(maxWidth: .infinity)
                                .frame(height: rowHeight)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .id(slot)
                    }
                }
                .scrollTargetLayout()
            }
            .contentMargins(.vertical, isWrapping ? 0 : verticalInset, for: .scrollContent)
            .scrollTargetBehavior(.viewAligned)
            .scrollPosition(id: $scrolledSlot, anchor: .center)
            .onScrollPhaseChange { _, newPhase in
                scrollPhase = newPhase
                if newPhase == .interacting {
                    programmaticTarget = nil
                } else if newPhase == .idle {
                    programmaticTarget = nil
                    if scrolledSlot?.item != selection {
                        snapSilently(to: anchorSlot(for: selection))
                    } else if isWrapping,
                              let slot = scrolledSlot,
                              slot.cycle != Self.centerCycle,
                              slot.item == selection {
                        snapSilently(to: WheelSlot(cycle: Self.centerCycle, item: slot.item))
                    }
                }
            }
            .mask {
                LinearGradient(
                    stops: [
                        .init(color: .black.opacity(0.36), location: 0.0),
                        .init(color: .black, location: 0.24),
                        .init(color: .black, location: 0.76),
                        .init(color: .black.opacity(0.36), location: 1.0),
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )
            }
        }
        .frame(height: totalHeight)
        .sensoryFeedback(.selection, trigger: hapticCount)
        .onAppear {
            scrolledSlot = anchorSlot(for: selection)
        }
        .onChange(of: scrolledSlot) { _, newValue in
            guard let slot = newValue else { return }
            if let target = programmaticTarget {
                if slot.item == target {
                    programmaticTarget = nil
                }
                return
            }
            guard slot.item != selection else { return }
            emitUserSelectionHaptic()
            selection = slot.item
        }
        .onChange(of: selection) { _, newValue in
            guard !isUserScrolling, scrolledSlot?.item != newValue else { return }
            programmaticTarget = newValue
            withAnimation(.spring(duration: 0.28, bounce: 0.08)) {
                scrolledSlot = anchorSlot(for: newValue)
            }
        }
        .onChange(of: items) { _, _ in
            if let current = scrolledSlot, !slots.contains(current) {
                snapSilently(to: anchorSlot(for: selection))
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(semanticLabel)
        .accessibilityValue(valueLabel(selection))
        .accessibilityAdjustableAction { direction in
            let current = items.firstIndex(of: selection) ?? 0
            let delta = direction == .increment ? 1 : -1
            let next = isWrapping
                ? BraunTumblerMath.wrappedIndex(current: current, delta: delta, count: items.count)
                : BraunTumblerMath.steppedIndex(current: current, delta: delta, count: items.count)
            guard next != current, items.indices.contains(next) else { return }
            emitUserSelectionHaptic()
            selection = items[next]
        }
    }
}
