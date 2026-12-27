import SwiftUI

/// Pure index math shared by `BraunTumblerWheel` and unit tests.
public enum BraunTumblerMath {
    public nonisolated static func steppedIndex(current: Int, delta: Int, count: Int) -> Int {
        guard count > 0 else { return 0 }
        let clampedCurrent = min(count - 1, max(0, current))
        return min(count - 1, max(0, clampedCurrent + delta))
    }
}

/// Native SwiftUI 6 vertical snap-wheel with a centered Liquid Glass refraction window.
/// Uses `scrollTargetBehavior(.viewAligned)` and `scrollPosition(id:anchor:)` for
/// smooth trackpad/touch inertia and zero idle CPU cost.
public struct BraunTumblerWheel<Item: Hashable & Sendable, RowContent: View>: View {
    public let items: [Item]
    @Binding public var selection: Item
    public let rowHeight: CGFloat
    public let visibleRows: Int
    public let semanticLabel: String
    public let valueLabel: (Item) -> String
    private let row: (Item, Bool) -> RowContent

    @State private var scrolledId: Item?

    public init(
        items: [Item],
        selection: Binding<Item>,
        rowHeight: CGFloat = 44,
        visibleRows: Int = 3,
        semanticLabel: String,
        valueLabel: @escaping (Item) -> String,
        @ViewBuilder row: @escaping (Item, Bool) -> RowContent
    ) {
        self.items = items
        self._selection = selection
        self.rowHeight = max(32, rowHeight)
        self.visibleRows = max(3, visibleRows % 2 == 1 ? visibleRows : visibleRows + 1)
        self.semanticLabel = semanticLabel
        self.valueLabel = valueLabel
        self.row = row
    }

    private var totalHeight: CGFloat {
        rowHeight * CGFloat(visibleRows)
    }

    private var verticalInset: CGFloat {
        rowHeight * CGFloat(visibleRows - 1) / 2
    }

    public var body: some View {
        ZStack {
            Color.clear
                .frame(maxWidth: .infinity)
                .frame(height: rowHeight)
                .braunGlassSurface(cornerRadius: 12, interactive: false)
                .allowsHitTesting(false)

            ScrollView(.vertical, showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    ForEach(items, id: \.self) { item in
                        let isSelected = item == selection
                        Button {
                            guard !isSelected else { return }
                            withAnimation(.spring(duration: 0.28, bounce: 0.08)) {
                                scrolledId = item
                            }
                        } label: {
                            row(item, isSelected)
                                .frame(maxWidth: .infinity)
                                .frame(height: rowHeight)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .id(item)
                    }
                }
                .scrollTargetLayout()
            }
            .contentMargins(.vertical, verticalInset, for: .scrollContent)
            .scrollTargetBehavior(.viewAligned)
            .scrollPosition(id: $scrolledId, anchor: .center)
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
        .sensoryFeedback(.selection, trigger: selection)
        .onAppear {
            scrolledId = selection
        }
        .onChange(of: scrolledId) { _, newValue in
            guard let newValue, newValue != selection else { return }
            selection = newValue
        }
        .onChange(of: selection) { _, newValue in
            guard scrolledId != newValue else { return }
            withAnimation(.spring(duration: 0.28, bounce: 0.08)) {
                scrolledId = newValue
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(semanticLabel)
        .accessibilityValue(valueLabel(selection))
        .accessibilityAdjustableAction { direction in
            let current = items.firstIndex(of: selection) ?? 0
            let delta = direction == .increment ? 1 : -1
            let next = BraunTumblerMath.steppedIndex(current: current, delta: delta, count: items.count)
            guard next != current, items.indices.contains(next) else { return }
            selection = items[next]
        }
    }
}
