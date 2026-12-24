import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';

/// Pure-frontend first-time station onboarding screen built strictly from
/// Bellbird's 10-element Braun primitives (no duplicate horizontal line ruler).
///
/// Tapping any station smoothly previews its OKLCH chassis palette with zero
/// NPU calls; only tapping `加载频段` triggers [onLoadStation].
class FirstTimeStationOnboardingPage extends StatefulWidget {
  const FirstTimeStationOnboardingPage({
    super.key,
    this.stations = FmStation.defaultStations,
    this.initialStationId,
    required this.onLoadStation,
    this.onOpenSettings,
    this.languageController,
  });

  final List<FmStation> stations;
  final String? initialStationId;
  final ValueChanged<FmStation> onLoadStation;
  final VoidCallback? onOpenSettings;
  final AppLanguageController? languageController;

  @override
  State<FirstTimeStationOnboardingPage> createState() =>
      _FirstTimeStationOnboardingPageState();
}

class _FirstTimeStationOnboardingPageState
    extends State<FirstTimeStationOnboardingPage> {
  static const List<FontFeature> _tabularNums = [FontFeature.tabularFigures()];

  late String _selectedId;

  List<FmStation> get _stations =>
      widget.stations.isEmpty ? FmStation.defaultStations : widget.stations;

  FmStation get _selected =>
      _stations.where((s) => s.id == _selectedId).firstOrNull ??
      _stations.first;

  @override
  void initState() {
    super.initState();
    final preferred = widget.initialStationId;
    if (preferred != null && _stations.any((s) => s.id == preferred)) {
      _selectedId = preferred;
    } else {
      _selectedId = _stations.first.id;
    }
  }

  @override
  void didUpdateWidget(FirstTimeStationOnboardingPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_stations.any((s) => s.id == _selectedId)) {
      _selectedId = _stations.first.id;
    }
  }

  void _selectStation(FmStation station) {
    if (station.id == _selectedId) return;
    HapticFeedback.selectionClick();
    setState(() => _selectedId = station.id);
  }

  @override
  Widget build(BuildContext context) {
    final child = Builder(builder: _buildScaffold);
    return widget.languageController == null
        ? child
        : AppLanguageScope(
            controller: widget.languageController!,
            child: child,
          );
  }

  Widget _buildScaffold(BuildContext context) {
    final s = AppStrings.of(context);
    final selected = _selected;
    final pal = selected.palette;
    final overlay = (pal.isLight
            ? SystemUiOverlayStyle.dark
            : SystemUiOverlayStyle.light)
        .copyWith(
          statusBarColor: Colors.transparent,
          systemNavigationBarColor: Colors.transparent,
          systemNavigationBarDividerColor: Colors.transparent,
        );
    final bottomSafe = MediaQuery.paddingOf(context).bottom;

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: overlay,
      child: Scaffold(
        key: const Key('fm_onboarding_page'),
        backgroundColor: pal.surfaceBottom,
        body: DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: const Alignment(-0.2, -1.0),
              end: const Alignment(0.2, 1.0),
              colors: [pal.surfaceTop, pal.surfaceMid, pal.surfaceBottom],
              stops: const [0.0, 0.52, 1.0],
            ),
          ),
          child: SafeArea(
            bottom: false,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Minimal header row
                Padding(
                  padding: const EdgeInsets.fromLTRB(22, 10, 10, 2),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          'Bellbird · Infinity FM',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: pal.inkSecondary,
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            letterSpacing: 0.6,
                            fontFeatures: _tabularNums,
                          ),
                        ),
                      ),
                      if (widget.onOpenSettings != null)
                        Semantics(
                          button: true,
                          label: s.systemSettingsTooltip,
                          child: SizedBox(
                            width: 44,
                            height: 44,
                            child: Material(
                              color: Colors.transparent,
                              child: InkWell(
                                key: const Key('fm_onboarding_settings_btn'),
                                borderRadius: BorderRadius.circular(22),
                                splashColor: pal.ink.withValues(alpha: 0.08),
                                highlightColor: pal.ink.withValues(alpha: 0.05),
                                onTap: widget.onOpenSettings,
                                child: Center(
                                  child: PlayerIcon(
                                    PlayerSymbol.settings,
                                    size: 20,
                                    color: pal.iconMuted,
                                  ),
                                ),
                              ),
                            ),
                          ),
                        )
                      else
                        const SizedBox(height: 44),
                    ],
                  ),
                ),

                // Scrollable hero + station catalog so small screens @ 1.35x never overflow
                Expanded(
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(22, 6, 22, 16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Text(
                          s.radioOnboardingPickTitle,
                          style: TextStyle(
                            color: pal.ink,
                            fontSize: 22,
                            fontWeight: FontWeight.w700,
                            letterSpacing: -0.4,
                          ),
                        ),
                        const SizedBox(height: 18),

                        // Sculptural tabular frequency hero readout (no ruler!)
                        KeyedSubtree(
                          key: const Key('fm_onboarding_hero'),
                          child: Container(
                            padding: const EdgeInsets.only(bottom: 18),
                            decoration: BoxDecoration(
                              border: Border(
                                bottom: BorderSide(
                                  color: pal.hairline,
                                  width: 0.8,
                                ),
                              ),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                FittedBox(
                                  fit: BoxFit.scaleDown,
                                  alignment: Alignment.centerLeft,
                                  child: Text(
                                    'FM ${selected.formattedFrequency}',
                                    key: const Key('fm_onboarding_hero_freq'),
                                    maxLines: 1,
                                    style: TextStyle(
                                      color: pal.ink,
                                      fontSize: 44,
                                      fontWeight: FontWeight.w700,
                                      height: 1.05,
                                      letterSpacing: -1.2,
                                      fontFeatures: _tabularNums,
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 8),
                                Row(
                                  children: [
                                    Container(
                                      width: 7,
                                      height: 7,
                                      decoration: BoxDecoration(
                                        color: pal.accent,
                                        shape: BoxShape.circle,
                                      ),
                                    ),
                                    const SizedBox(width: 8),
                                    Expanded(
                                      child: Text(
                                        '${selected.shortDisplayName(s)} · ${selected.bpm} BPM',
                                        key: const Key(
                                          'fm_onboarding_hero_meta',
                                        ),
                                        maxLines: 2,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(
                                          color: pal.inkSecondary,
                                          fontSize: 13.5,
                                          fontWeight: FontWeight.w500,
                                          fontFeatures: _tabularNums,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(height: 4),

                        // Hairline-etched station catalog
                        for (final st in _stations)
                          KeyedSubtree(
                            key: Key('fm_onboarding_station_${st.id}'),
                            child: BraunEtchedRow(
                              palette: pal,
                              leadingDotColor: st.palette.accent,
                              title: st.shortDisplayName(s),
                              subtitle:
                                  'FM ${st.formattedFrequency} · ${st.bpm} BPM',
                              trailingText: st.id == selected.id
                                  ? s.radioOnboardingSelectedTag
                                  : null,
                              trailingKey: st.id == selected.id
                                  ? Key('fm_onboarding_selected_${st.id}')
                                  : null,
                              isActiveState: st.id == selected.id,
                              titleMaxLines: 1,
                              subtitleMaxLines: 1,
                              onTap: () => _selectStation(st),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),

                // Single pinned primary CTA
                Container(
                  padding: EdgeInsets.fromLTRB(22, 12, 22, bottomSafe + 16),
                  decoration: BoxDecoration(
                    border: Border(
                      top: BorderSide(color: pal.hairline, width: 0.8),
                    ),
                  ),
                  child: BraunPrimaryButton(
                    palette: pal,
                    buttonKey: const Key('fm_onboarding_load_btn'),
                    label: s.radioOnboardingLoadStation,
                    onPressed: () {
                      HapticFeedback.lightImpact();
                      widget.onLoadStation(selected);
                    },
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
