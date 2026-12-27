import BellbirdCore
import SwiftUI

/// Single-row horizontal Liquid Glass station selector rail shared by
/// `StationComposerView` and `StationOnboardingView`.
public struct StationGlassRail: View {
    public let stations: [FmStation]
    public let selectedStationId: String
    public let showFrequency: Bool
    public let onSelect: (FmStation) -> Void

    @Environment(\.braunPalette) private var pal
    @Namespace private var railSpace

    public init(
        stations: [FmStation],
        selectedStationId: String,
        showFrequency: Bool = true,
        onSelect: @escaping (FmStation) -> Void
    ) {
        self.stations = stations
        self.selectedStationId = selectedStationId
        self.showFrequency = showFrequency
        self.onSelect = onSelect
    }

    public var body: some View {
        let sorted = stations.sorted { $0.frequencyMhz < $1.frequencyMhz }
        HStack(spacing: 8) {
            ScrollViewReader { proxy in
                ScrollView(.horizontal, showsIndicators: false) {
                    BraunGlassContainer(spacing: 8) {
                        HStack(spacing: 4) {
                            ForEach(sorted) { st in
                                StationRailItem(
                                    station: st,
                                    isSelected: st.id == selectedStationId,
                                    showFrequency: showFrequency,
                                    namespace: railSpace,
                                    onTap: {
                                        withAnimation(.spring(duration: 0.3, bounce: 0.08)) {
                                            onSelect(st)
                                        }
                                    }
                                )
                                .id(st.id)
                            }
                        }
                        .scrollTargetLayout()
                        .padding(.horizontal, 2)
                        .padding(.vertical, 2)
                    }
                }
                .scrollTargetBehavior(.viewAligned)
                .onAppear {
                    proxy.scrollTo(selectedStationId, anchor: .center)
                }
                .onChange(of: selectedStationId) { _, newId in
                    withAnimation(.spring(duration: 0.3, bounce: 0.08)) {
                        proxy.scrollTo(newId, anchor: .center)
                    }
                }
            }

            Menu {
                ForEach(sorted) { st in
                    Button {
                        onSelect(st)
                    } label: {
                        if st.id == selectedStationId {
                            Label("\(st.localizedDisplayName)  \(st.formattedFrequency)", systemImage: "checkmark")
                        } else {
                            Text("\(st.localizedDisplayName)  \(st.formattedFrequency)")
                        }
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    Text("全部")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(pal.ink)
                    BraunIcon(.chevronDown, size: 11, color: pal.iconMuted)
                }
                .padding(.horizontal, 10)
                .frame(height: 36)
                .braunGlassCapsule(interactive: true)
            }
            #if os(macOS)
            .menuStyle(.borderlessButton)
            #endif
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityLabel("全部电台")
        }
        .frame(minHeight: 40)
    }
}

private struct StationRailItem: View {
    let station: FmStation
    let isSelected: Bool
    let showFrequency: Bool
    let namespace: Namespace.ID
    let onTap: () -> Void

    @Environment(\.braunPalette) private var pal
    @State private var isHovered = false

    var body: some View {
        let targetPal = MorandiPalette.byIndex(station.paletteIndex)
        let dotColor = (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
        let content = HStack(spacing: 6) {
            Circle()
                .fill(dotColor.opacity(isSelected ? 1.0 : 0.72))
                .frame(width: isSelected ? 7 : 6, height: isSelected ? 7 : 6)
            Text(station.localizedDisplayName)
                .font(.system(size: 13.5, weight: isSelected ? .semibold : .regular))
                .foregroundStyle(isSelected ? pal.ink : (isHovered ? pal.ink : pal.inkSecondary))
                .lineLimit(1)
            if isSelected && showFrequency {
                Text(station.formattedFrequency)
                    .font(.system(size: 11.5, weight: .medium))
                    .monospacedDigit()
                    .foregroundStyle(pal.accent)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, isSelected ? 12 : 8)
        .frame(height: isSelected ? 36 : 40)
        .fixedSize(horizontal: true, vertical: false)
        .contentShape(Capsule())

        Button(action: onTap) {
            if isSelected {
                content
                    .braunGlassCapsule(interactive: true)
                    .braunGlassSelectionID("activeStation", in: namespace)
            } else {
                content
            }
        }
        .buttonStyle(.plain)
        .frame(minHeight: 40)
        .onHover { isHovered = $0 }
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityLabel("\(station.localizedDisplayName) \(station.formattedFrequency) MHz")
    }
}
