import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import 'music_radio_models.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';

/// v4 cardless hairline drawer for tuning Infinity FM prompts, BPM, and optional lyrics.
Future<MusicTuneConfig?> showRadioTuneSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required MusicTuneConfig currentTune,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<MusicTuneConfig>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _RadioTuneSheetContent(
        palette: palette,
        initialTune: currentTune,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _RadioTuneSheetContent extends StatefulWidget {
  const _RadioTuneSheetContent({
    required this.palette,
    required this.initialTune,
  });

  final MorandiPalette palette;
  final MusicTuneConfig initialTune;

  @override
  State<_RadioTuneSheetContent> createState() => _RadioTuneSheetContentState();
}

class _RadioTuneSheetContentState extends State<_RadioTuneSheetContent> {
  late String _presetId;
  late int? _bpm;
  late bool _lyricsEdited;
  late bool _rollingContinuation;
  late bool _fastStart;
  late MusicRenderMode _renderMode;
  late final TextEditingController _captionCtrl;
  late final TextEditingController _lyricsCtrl;

  @override
  void initState() {
    super.initState();
    _presetId = widget.initialTune.presetId;
    _bpm = widget.initialTune.bpm;
    _lyricsEdited = widget.initialTune.customLyrics != null;
    _rollingContinuation = widget.initialTune.rollingContinuation;
    _fastStart = widget.initialTune.fastStart;
    _renderMode = widget.initialTune.renderMode;
    _captionCtrl = TextEditingController(text: widget.initialTune.customCaption);
    _lyricsCtrl = TextEditingController(
      text:
          widget.initialTune.customLyrics ??
          widget.initialTune.preset.defaultLyrics,
    );
  }

  @override
  void dispose() {
    _captionCtrl.dispose();
    _lyricsCtrl.dispose();
    super.dispose();
  }

  void _apply() {
    HapticFeedback.lightImpact();
    Navigator.of(context).pop(
      MusicTuneConfig(
        presetId: _presetId,
        customCaption: _captionCtrl.text.trim(),
        customLyrics: _lyricsEdited ? _lyricsCtrl.text.trim() : null,
        bpm: _bpm,
        durationSecs: widget.initialTune.durationSecs,
        rollingContinuation: _rollingContinuation,
        fastStart: _fastStart,
        renderMode: _renderMode,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final selectedPreset = RadioPreset.byId(_presetId);
    final activeBpm = (_bpm ?? selectedPreset.bpm).clamp(60, 180);
    final hairline = sheetInk.withValues(alpha: 0.14);
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        key: const Key('radio_tune_sheet'),
        tint: pal.surfaceFlat,
        title: s.radioTuneSheetTitle,
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                s.radioTunePresetsLabel,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  for (final preset in RadioPreset.defaultPresets)
                    _PresetChip(
                      key: Key('radio_tune_preset_${preset.id}'),
                      label: preset.localizedName(s),
                      selected: preset.id == _presetId,
                      accent: pal.accent,
                      hairline: hairline,
                      onTap: () {
                        HapticFeedback.selectionClick();
                        setState(() {
                          _presetId = preset.id;
                          if (!_lyricsEdited) {
                            _lyricsCtrl.text = preset.defaultLyrics;
                          }
                        });
                      },
                    ),
                ],
              ),
              const SizedBox(height: 18),
              Divider(height: 1, thickness: 0.8, color: hairline),
              const SizedBox(height: 14),
              // Style prompt
              Text(
                s.radioTunePromptLabel,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: 6),
              TextField(
                key: const Key('radio_tune_caption_field'),
                controller: _captionCtrl,
                maxLines: 2,
                minLines: 1,
                style: const TextStyle(color: sheetInk, fontSize: 14),
                decoration: InputDecoration(
                  hintText: s.radioTunePromptHint,
                  hintStyle: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.62),
                    fontSize: 13.5,
                  ),
                  enabledBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: hairline, width: 0.9),
                  ),
                  focusedBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: pal.accent, width: 1.2),
                  ),
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(vertical: 8),
                ),
              ),
              const SizedBox(height: 18),
              // BPM slider + Auto switch
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioTuneBpmLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    _bpm == null ? '${s.radioTuneBpmAuto} ($activeBpm)' : '$activeBpm',
                    key: const Key('radio_tune_bpm_value'),
                    style: TextStyle(
                      color: _bpm == null ? sheetMuted : sheetInk,
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                  const SizedBox(width: 10),
                  TextButton(
                    key: const Key('radio_tune_bpm_auto'),
                    onPressed: () {
                      HapticFeedback.selectionClick();
                      setState(() {
                        _bpm = _bpm == null ? selectedPreset.bpm : null;
                      });
                    },
                    style: TextButton.styleFrom(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 4,
                      ),
                      minimumSize: const Size(48, 48),
                      tapTargetSize: MaterialTapTargetSize.padded,
                      shape: StadiumBorder(
                        side: BorderSide(
                          color: _bpm == null ? pal.accent : hairline,
                          width: 0.9,
                        ),
                      ),
                    ),
                    child: Text(
                      s.radioTuneBpmAuto,
                      style: TextStyle(
                        color: _bpm == null ? pal.accent : sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ],
              ),
              SliderTheme(
                data: SliderThemeData(
                  activeTrackColor: pal.accent,
                  inactiveTrackColor: hairline,
                  thumbColor: pal.accent,
                  trackHeight: 2.0,
                  thumbShape: const RoundSliderThumbShape(
                    enabledThumbRadius: 7,
                  ),
                ),
                child: Slider(
                  key: const Key('radio_tune_bpm_slider'),
                  min: 60,
                  max: 180,
                  divisions: 120,
                  value: activeBpm.toDouble(),
                  onChanged: (v) => setState(() => _bpm = v.round()),
                ),
              ),
              const SizedBox(height: 10),
              // Optional lyrics
              Text(
                s.radioTuneLyricsLabel,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: 6),
              TextField(
                key: const Key('radio_tune_lyrics_field'),
                controller: _lyricsCtrl,
                onChanged: (_) => _lyricsEdited = true,
                maxLines: 3,
                minLines: 1,
                style: const TextStyle(color: sheetInk, fontSize: 14),
                decoration: InputDecoration(
                  hintText: s.radioTuneLyricsHint,
                  hintStyle: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.62),
                    fontSize: 13.5,
                  ),
                  enabledBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: hairline, width: 0.9),
                  ),
                  focusedBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: pal.accent, width: 1.2),
                  ),
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(vertical: 8),
                ),
              ),
              const SizedBox(height: 16),
              Divider(height: 1, thickness: 0.8, color: hairline),
              const SizedBox(height: 12),
              Text(
                s.radioTuneRenderModeLabel,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: 4),
              Wrap(
                spacing: 8,
                runSpacing: 4,
                children: [
                  _PresetChip(
                    key: const Key('radio_tune_render_extreme'),
                    label: s.radioTuneRenderExtremeLabel,
                    selected: _renderMode == MusicRenderMode.extreme,
                    accent: pal.accent,
                    hairline: hairline,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() => _renderMode = MusicRenderMode.extreme);
                    },
                  ),
                  _PresetChip(
                    key: const Key('radio_tune_render_turbo'),
                    label: s.radioTuneRenderTurboLabel,
                    selected: _renderMode == MusicRenderMode.turbo,
                    accent: pal.accent,
                    hairline: hairline,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() => _renderMode = MusicRenderMode.turbo);
                    },
                  ),
                  _PresetChip(
                    key: const Key('radio_tune_render_studio'),
                    label: s.radioTuneRenderStudioLabel,
                    selected: _renderMode == MusicRenderMode.studio,
                    accent: pal.accent,
                    hairline: hairline,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() => _renderMode = MusicRenderMode.studio);
                    },
                  ),
                ],
              ),
              const SizedBox(height: 2),
              Text(
                s.radioTuneRenderModeHint,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 11.5,
                  height: 1.3,
                ),
              ),
              const SizedBox(height: 12),
              Divider(height: 1, thickness: 0.8, color: hairline),
              const SizedBox(height: 4),
              _HairlineSwitchRow(
                switchKey: const Key('radio_tune_fast_start_switch'),
                label: s.radioTuneFastStartLabel,
                hint: s.radioTuneFastStartHint,
                value: _fastStart,
                accent: pal.accent,
                hairline: hairline,
                onChanged: (v) {
                  HapticFeedback.selectionClick();
                  setState(() => _fastStart = v);
                },
              ),
              _HairlineSwitchRow(
                switchKey: const Key('radio_tune_rolling_switch'),
                label: s.radioTuneRollingLabel,
                hint: s.radioTuneRollingHint,
                value: _rollingContinuation,
                accent: pal.accent,
                hairline: hairline,
                onChanged: (v) {
                  HapticFeedback.selectionClick();
                  setState(() => _rollingContinuation = v);
                },
              ),
              const SizedBox(height: 16),
              FilledButton(
                key: const Key('radio_tune_apply_btn'),
                onPressed: _apply,
                style: FilledButton.styleFrom(
                  backgroundColor: pal.accent,
                  foregroundColor: pal.surfaceBottom,
                  minimumSize: const Size(double.infinity, 48),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                child: Text(
                  s.radioTuneApplyBtn,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 14.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _HairlineSwitchRow extends StatelessWidget {
  const _HairlineSwitchRow({
    required this.switchKey,
    required this.label,
    required this.hint,
    required this.value,
    required this.accent,
    required this.hairline,
    required this.onChanged,
  });

  final Key switchKey;
  final String label;
  final String hint;
  final bool value;
  final Color accent;
  final Color hairline;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: () => onChanged(!value),
      borderRadius: BorderRadius.circular(10),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 56),
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      label,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 13.5,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      hint,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 11.5,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              Switch(
                key: switchKey,
                value: value,
                activeThumbColor: accent,
                activeTrackColor: accent.withValues(alpha: 0.35),
                inactiveThumbColor: sheetMuted,
                inactiveTrackColor: Colors.transparent,
                trackOutlineColor: WidgetStateProperty.resolveWith(
                  (states) =>
                      states.contains(WidgetState.selected) ? accent : hairline,
                ),
                onChanged: onChanged,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _PresetChip extends StatelessWidget {
  const _PresetChip({
    super.key,
    required this.label,
    required this.selected,
    required this.accent,
    required this.hairline,
    required this.onTap,
  });

  final String label;
  final bool selected;
  final Color accent;
  final Color hairline;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(999),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
        child: Center(
          widthFactor: 1.0,
          child: Container(
            constraints: const BoxConstraints(minHeight: 34),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(
              color: selected
                  ? accent.withValues(alpha: 0.16)
                  : Colors.transparent,
              borderRadius: BorderRadius.circular(999),
              border: Border.all(
                color: selected ? accent : hairline,
                width: selected ? 1.0 : 0.8,
              ),
            ),
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: selected ? sheetInk : sheetMuted,
                fontSize: 12.5,
                fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
              ),
            ),
          ),
        ),
      ),
    );
  }
}
