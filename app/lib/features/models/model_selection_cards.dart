import 'package:material_ui/material_ui.dart';

import 'model_selection_controller.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_guide_info.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';

/// Formats a model file size in GB, MB, or KB (empty string when `<= 0`).
String formatModelSize(int bytes) {
  if (bytes <= 0) return '';
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  if (bytes >= gib) {
    return '${(bytes / gib).toStringAsFixed(2)} GB';
  }
  if (bytes >= mib) {
    return '${(bytes / mib).toStringAsFixed(0)} MB';
  }
  return '${(bytes / 1024).toStringAsFixed(0)} KB';
}

String _formatTelemetryBytes(int bytes) {
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  if (bytes >= gib) {
    return '${(bytes / gib).toStringAsFixed(2)} GB';
  }
  if (bytes >= mib) {
    return '${(bytes / mib).toStringAsFixed(1)} MB';
  }
  if (bytes >= 1024) {
    return '${(bytes / 1024).toStringAsFixed(0)} KB';
  }
  return '$bytes B';
}

String _formatBytePair(int processed, int total) {
  if (processed < 0 && total <= 0) return '';
  final safeProcessed = processed < 0 ? 0 : processed;
  if (total <= 0) {
    return safeProcessed > 0 ? _formatTelemetryBytes(safeProcessed) : '';
  }
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  if (total >= gib) {
    return '${(safeProcessed / gib).toStringAsFixed(2)} / ${(total / gib).toStringAsFixed(2)} GB';
  }
  if (total >= mib) {
    return '${(safeProcessed / mib).toStringAsFixed(1)} / ${(total / mib).toStringAsFixed(1)} MB';
  }
  return '${_formatTelemetryBytes(safeProcessed)} / ${_formatTelemetryBytes(total)}';
}

String _formatTransferSpeed(int bytesPerSecond) {
  if (bytesPerSecond <= 0) return '';
  const mib = 1024 * 1024;
  if (bytesPerSecond >= mib) {
    return '${(bytesPerSecond / mib).toStringAsFixed(1)} MB/s';
  }
  if (bytesPerSecond >= 1024) {
    return '${(bytesPerSecond / 1024).toStringAsFixed(0)} KB/s';
  }
  return '$bytesPerSecond B/s';
}

/// Compact section eyebrow label shared across model selection sections.
class ModelSectionLabel extends StatelessWidget {
  const ModelSectionLabel({
    super.key,
    required this.label,
    required this.pal,
  });

  final String label;
  final MorandiPalette pal;

  @override
  Widget build(BuildContext context) {
    return Text(
      label,
      style: TextStyle(
        color: pal.inkSecondary.withValues(alpha: 0.88),
        fontSize: 12.5,
        fontWeight: FontWeight.w500,
        letterSpacing: 0.2,
      ),
    );
  }
}

/// Hairline-framed inline notice shown in manage mode for unsupported chips.
class ModelManageChipNotice extends StatelessWidget {
  const ModelManageChipNotice({
    super.key,
    required this.guide,
    required this.pal,
    required this.hairline,
    required this.onOpenSupportedDevices,
    required this.onCopyHardware,
  });

  final DeviceModelGuideInfo guide;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback onOpenSupportedDevices;
  final VoidCallback onCopyHardware;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final isUnsupported =
        guide.chipSupportState == ChipSupportState.unsupported;
    final message = isUnsupported
        ? s.chipManageUnsupportedNotice(guide.unsupportedReason)
        : s.chipManageNeedsAdaptationNotice;
    final actionLabel = isUnsupported
        ? s.chipManageViewDevicesLink
        : s.chipManageCopyHardwareLink;
    return KeyedSubtree(
      key: const Key('chip_manage_notice'),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Divider(height: 1, thickness: 0.8, color: hairline),
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  message,
                  style: TextStyle(
                    color: pal.inkSecondary,
                    fontSize: 13,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 6),
                TextButton(
                  key: const Key('chip_manage_notice_action'),
                  onPressed: isUnsupported
                      ? onOpenSupportedDevices
                      : onCopyHardware,
                  style: TextButton.styleFrom(
                    foregroundColor: pal.accent,
                    padding: EdgeInsets.zero,
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  child: Text(
                    actionLabel,
                    style: const TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ],
            ),
          ),
          Divider(height: 1, thickness: 0.8, color: hairline),
        ],
      ),
    );
  }
}

/// Full-screen onboarding guidance shown when the device chipset is unsupported
/// or still awaiting adaptation.
class ModelChipGuidanceBody extends StatelessWidget {
  const ModelChipGuidanceBody({
    super.key,
    required this.topBar,
    required this.guide,
    required this.pal,
    required this.hairline,
    required this.onOpenSupportedDevices,
    required this.onOpenDeviceReport,
    required this.onOpenDetectRelease,
    required this.onCopyHardware,
  });

  final Widget topBar;
  final DeviceModelGuideInfo guide;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback onOpenSupportedDevices;
  final VoidCallback onOpenDeviceReport;
  final VoidCallback onOpenDetectRelease;
  final VoidCallback onCopyHardware;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final isUnsupported =
        guide.chipSupportState == ChipSupportState.unsupported;
    final chipLabel = guide.localizedChipLabel(
      isZh: s.isZh,
      unknownLabel: s.chipUnknownFallbackName,
    );
    final isDetectOnly = !isUnsupported && guide.supportTier == 'detect_only';
    final title = isUnsupported
        ? s.chipUnsupportedTitle
        : (isDetectOnly ? s.chipDetectOnlyTitle : s.chipUnknownTitle);
    final subtitle = isUnsupported
        ? s.chipUnsupportedBody(guide.unsupportedReason, chipLabel)
        : (isDetectOnly ? s.chipDetectOnlyBody(chipLabel) : s.chipUnknownBody);
    final summary = guide.sanitizedHardwareSummary();

    return KeyedSubtree(
      key: Key(
        isUnsupported
            ? 'chip_guidance_unsupported'
            : 'chip_guidance_needs_adaptation',
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          topBar,
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.fromLTRB(22, 16, 22, 16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    title,
                    style: TextStyle(
                      color: pal.ink,
                      fontSize: 28,
                      fontWeight: FontWeight.w600,
                      letterSpacing: -0.6,
                      height: 1.15,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    subtitle,
                    style: TextStyle(
                      color: pal.inkSecondary,
                      fontSize: 14.5,
                      height: 1.55,
                    ),
                  ),
                  const SizedBox(height: 28),
                  if (isUnsupported) ...[
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    _GuidanceKeyValueRow(
                      label: s.chipDetectedLabel,
                      value: chipLabel,
                      pal: pal,
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    _GuidanceKeyValueRow(
                      label: s.chipSupportedRangeLabel,
                      value: s.chipSupportedRangeValue,
                      pal: pal,
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                  ] else ...[
                    Text(
                      s.chipSanitizedInfoLabel,
                      style: TextStyle(
                        color: pal.inkSecondary.withValues(alpha: 0.88),
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                        letterSpacing: 0.1,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      child: SelectableText(
                        summary,
                        key: const Key('chip_sanitized_summary'),
                        style: TextStyle(
                          color: pal.ink,
                          fontSize: 13,
                          height: 1.65,
                          fontFamily: 'monospace',
                          fontFamilyFallback: const [
                            'MiSans',
                            'Noto Sans Mono CJK SC',
                            'Noto Sans CJK SC',
                            'Droid Sans Fallback',
                            'monospace',
                          ],
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                  ],
                ],
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (isUnsupported) ...[
                  FilledButton(
                    key: const Key('chip_primary_btn'),
                    onPressed: onOpenSupportedDevices,
                    style: FilledButton.styleFrom(
                      backgroundColor: pal.accent,
                      foregroundColor: pal.surfaceBottom,
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipViewSupportedDevicesBtn,
                      style: const TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton(
                    key: const Key('chip_secondary_btn'),
                    onPressed: onOpenDeviceReport,
                    style: OutlinedButton.styleFrom(
                      foregroundColor: pal.ink,
                      side: BorderSide(color: hairline, width: 1.0),
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipRequestDeviceBtn,
                      style: const TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ] else ...[
                  FilledButton(
                    key: const Key('chip_copy_hardware_btn'),
                    onPressed: onCopyHardware,
                    style: FilledButton.styleFrom(
                      backgroundColor: pal.accent,
                      foregroundColor: pal.surfaceBottom,
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipCopyHardwareBtn,
                      style: const TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton(
                    key: const Key('chip_submit_report_btn'),
                    onPressed: onOpenDeviceReport,
                    style: OutlinedButton.styleFrom(
                      foregroundColor: pal.ink,
                      side: BorderSide(color: hairline, width: 1.0),
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipSubmitReportBtn,
                      style: const TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  TextButton(
                    key: const Key('chip_download_detect_btn'),
                    onPressed: onOpenDetectRelease,
                    style: TextButton.styleFrom(
                      foregroundColor: pal.inkSecondary,
                      minimumSize: const Size(double.infinity, 38),
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                    child: Text(
                      s.chipDownloadDetectBtn,
                      style: const TextStyle(fontSize: 13),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _GuidanceKeyValueRow extends StatelessWidget {
  const _GuidanceKeyValueRow({
    required this.label,
    required this.value,
    required this.pal,
  });

  final String label;
  final String value;
  final MorandiPalette pal;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: TextStyle(
              color: pal.inkSecondary.withValues(alpha: 0.85),
              fontSize: 12.5,
            ),
          ),
          const SizedBox(height: 5),
          Text(
            value,
            style: TextStyle(
              color: pal.ink,
              fontSize: 15,
              fontWeight: FontWeight.w500,
              height: 1.4,
            ),
          ),
        ],
      ),
    );
  }
}

/// Hairline-separated row representing an installed local or active model.
class ModelInstalledRow extends StatelessWidget {
  const ModelInstalledRow({
    super.key,
    this.rowKey,
    this.benchmarkTriggerKey,
    this.deleteButtonKey,
    required this.title,
    required this.subtitle,
    required this.sizeLabel,
    required this.selected,
    this.incompatible = false,
    this.isMusic = false,
    required this.pal,
    required this.onTap,
    this.benchmarkActionLabel,
    this.onBenchmarkTap,
    this.deleteTooltip,
    this.onDeleteTap,
  });

  final Key? rowKey;
  final Key? benchmarkTriggerKey;
  final Key? deleteButtonKey;
  final String title;
  final String subtitle;
  final String sizeLabel;
  final bool selected;
  final bool incompatible;
  final bool isMusic;
  final MorandiPalette pal;
  final VoidCallback? onTap;
  final String? benchmarkActionLabel;
  final VoidCallback? onBenchmarkTap;
  final String? deleteTooltip;
  final VoidCallback? onDeleteTap;

  @override
  Widget build(BuildContext context) {
    final content = Padding(
      padding: const EdgeInsets.symmetric(vertical: 15),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: ModelModalityGlyph(
              isMusic: isMusic,
              selected: !incompatible && selected,
              incompatible: incompatible,
              pal: pal,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(
                      child: Padding(
                        padding: EdgeInsets.only(
                          top: deleteButtonKey != null ? 3 : 0,
                        ),
                        child: Text(
                          title,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: incompatible ? pal.inkSecondary : pal.ink,
                            fontSize: 15.5,
                            height: 1.28,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ),
                    if (deleteButtonKey != null) ...[
                      const SizedBox(width: 4),
                      IconButton(
                        key: deleteButtonKey,
                        tooltip: deleteTooltip,
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.all(6),
                        constraints: const BoxConstraints(
                          minWidth: 32,
                          minHeight: 32,
                        ),
                        style: const ButtonStyle(
                          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        ),
                        onPressed: onDeleteTap,
                        icon: PlayerIcon(
                          PlayerSymbol.trash,
                          size: 18,
                          color: pal.inkSecondary.withValues(alpha: 0.72),
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 4),
                Row(
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    Expanded(
                      child: Wrap(
                        crossAxisAlignment: WrapCrossAlignment.center,
                        runSpacing: 2,
                        children: [
                          Text(
                            subtitle,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: (!incompatible && selected)
                                  ? pal.accent
                                  : pal.inkSecondary,
                              fontSize: 12.5,
                            ),
                          ),
                          if (sizeLabel.isNotEmpty)
                            Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  ' · ',
                                  style: TextStyle(
                                    color: pal.inkSecondary.withValues(
                                      alpha: 0.55,
                                    ),
                                    fontSize: 12.5,
                                  ),
                                ),
                                Flexible(
                                  child: Text(
                                    sizeLabel,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: pal.inkSecondary,
                                      fontSize: 12.5,
                                      fontFeatures: const [
                                        FontFeature.tabularFigures(),
                                      ],
                                    ),
                                  ),
                                ),
                              ],
                            ),
                        ],
                      ),
                    ),
                    if (benchmarkActionLabel != null &&
                        onBenchmarkTap != null) ...[
                      const SizedBox(width: 8),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 132),
                        child: InkWell(
                          key: benchmarkTriggerKey,
                          borderRadius: BorderRadius.circular(8),
                          onTap: onBenchmarkTap,
                          child: Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 4,
                              vertical: 4,
                            ),
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              alignment: Alignment.centerRight,
                              child: Text(
                                '$benchmarkActionLabel ›',
                                maxLines: 1,
                                style: TextStyle(
                                  color: pal.accent,
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w500,
                                  fontFeatures: const [
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );

    if (onTap == null) {
      return KeyedSubtree(key: rowKey, child: content);
    }

    return Semantics(
      selected: selected,
      button: true,
      child: InkWell(
        key: rowKey,
        onTap: onTap,
        child: content,
      ),
    );
  }
}

/// Hairline-separated row representing a catalog model entry.
class ModelCatalogRow extends StatelessWidget {
  const ModelCatalogRow({
    super.key,
    required this.entryId,
    required this.displayName,
    required this.sizeText,
    required this.subtitle,
    required this.isComingSoon,
    required this.isMusic,
    required this.isSelected,
    required this.showSelectedHighlight,
    required this.showRadio,
    required this.pal,
    required this.onTap,
  });

  final String entryId;
  final String displayName;
  final String sizeText;
  final String subtitle;
  final bool isComingSoon;
  final bool isMusic;
  final bool isSelected;
  final bool showSelectedHighlight;
  final bool showRadio;
  final MorandiPalette pal;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final titleColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.48)
        : pal.ink;
    final subColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.42)
        : pal.inkSecondary;

    final rowContent = Padding(
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: ModelModalityGlyph(
              isMusic: isMusic,
              selected: showSelectedHighlight,
              muted: isComingSoon,
              pal: pal,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  displayName,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: titleColor,
                    fontSize: 16,
                    height: 1.25,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                if (isComingSoon) ...[
                  const SizedBox(height: 4),
                  Text(
                    s.modelComingSoon,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(color: subColor, fontSize: 13),
                  ),
                ] else if (sizeText.isNotEmpty || subtitle.isNotEmpty) ...[
                  const SizedBox(height: 4),
                  Wrap(
                    crossAxisAlignment: WrapCrossAlignment.center,
                    runSpacing: 2,
                    children: [
                      if (sizeText.isNotEmpty)
                        Text(
                          sizeText,
                          key: Key('model_size_$entryId'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: subColor,
                            fontSize: 13,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      if (subtitle.isNotEmpty)
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            if (sizeText.isNotEmpty)
                              Text(
                                ' · ',
                                style: TextStyle(
                                  color: subColor.withValues(alpha: 0.65),
                                  fontSize: 13,
                                ),
                              ),
                            Flexible(
                              child: Text(
                                subtitle,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(color: subColor, fontSize: 13),
                              ),
                            ),
                          ],
                        ),
                    ],
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(width: 12),
          if (!isComingSoon)
            Padding(
              padding: const EdgeInsets.only(top: 5),
              child: showRadio
                  ? ModelRadioDot(
                      selected: isSelected,
                      accent: pal.accent,
                      ink: pal.ink,
                    )
                  : ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 96),
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text(
                          '${s.modelGetAction} ›',
                          maxLines: 1,
                          style: TextStyle(
                            color: pal.accent,
                            fontSize: 13.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ),
            ),
        ],
      ),
    );

    if (isComingSoon) {
      return Semantics(
        key: Key('model_row_$entryId'),
        enabled: false,
        child: rowContent,
      );
    }

    return Semantics(
      selected: isSelected,
      button: true,
      child: InkWell(
        key: Key('model_row_$entryId'),
        onTap: onTap,
        child: rowContent,
      ),
    );
  }
}

/// Segmented selector switching between CN mirror, international mirror, and
/// local folder import.
class ModelSourceSelector extends StatelessWidget {
  const ModelSourceSelector({
    super.key,
    required this.source,
    required this.disabled,
    required this.pal,
    required this.hairline,
    required this.onSelect,
  });

  final ModelSource source;
  final bool disabled;
  final MorandiPalette pal;
  final Color hairline;
  final ValueChanged<ModelSource> onSelect;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final options = [
      (ModelSource.cn, s.modelSourceCn, 'model_source_cn'),
      (ModelSource.intl, s.modelSourceIntl, 'model_source_intl'),
      (ModelSource.local, s.modelSourceLocal, 'model_source_local'),
    ];
    final hint = switch (source) {
      ModelSource.cn => s.modelSourceCnHint,
      ModelSource.intl => s.modelSourceIntlHint,
      ModelSource.local => s.modelSourceLocalHint,
    };

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ModelSectionLabel(label: s.modelSourceTitle, pal: pal),
        const SizedBox(height: 10),
        DecoratedBox(
          decoration: BoxDecoration(
            border: Border.all(color: hairline, width: 0.9),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            children: [
              for (var i = 0; i < options.length; i++) ...[
                if (i > 0) Container(width: 0.8, height: 34, color: hairline),
                Expanded(
                  child: Semantics(
                    selected: source == options[i].$1,
                    button: true,
                    child: InkWell(
                      key: Key(options[i].$3),
                      borderRadius: BorderRadius.horizontal(
                        left: i == 0 ? const Radius.circular(9) : Radius.zero,
                        right: i == options.length - 1
                            ? const Radius.circular(9)
                            : Radius.zero,
                      ),
                      onTap: disabled ? null : () => onSelect(options[i].$1),
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: source == options[i].$1
                              ? pal.accent.withValues(alpha: 0.18)
                              : Colors.transparent,
                          borderRadius: BorderRadius.horizontal(
                            left: i == 0
                                ? const Radius.circular(9)
                                : Radius.zero,
                            right: i == options.length - 1
                                ? const Radius.circular(9)
                                : Radius.zero,
                          ),
                        ),
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          child: Text(
                            options[i].$2,
                            maxLines: 1,
                            style: TextStyle(
                              color: source == options[i].$1
                                  ? pal.accent
                                  : pal.inkSecondary,
                              fontSize: 13,
                              fontWeight: source == options[i].$1
                                  ? FontWeight.w600
                                  : FontWeight.w400,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 8),
        Text(
          hint,
          key: const Key('model_source_hint'),
          style: TextStyle(
            color: pal.inkSecondary.withValues(alpha: 0.88),
            fontSize: 12.5,
            height: 1.35,
          ),
        ),
      ],
    );
  }
}

/// Unified 3-stage transfer progress card used for both online downloads and
/// local SAF file/folder imports.
class ModelTransferProgressFooter extends StatelessWidget {
  const ModelTransferProgressFooter({
    super.key,
    required this.isLocalImport,
    required this.stage,
    required this.lastActiveStep,
    required this.progress,
    required this.processedBytes,
    required this.totalBytes,
    required this.bytesPerSecond,
    required this.cancelling,
    required this.pal,
    required this.hairline,
    required this.onCancel,
    this.currentFileIndex,
    this.totalFiles,
  });

  final bool isLocalImport;
  final ModelDownloadStage stage;
  final int lastActiveStep;
  final double progress;
  final int processedBytes;
  final int totalBytes;
  final int bytesPerSecond;
  final int? currentFileIndex;
  final int? totalFiles;
  final bool cancelling;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final activeStep = switch (stage) {
      ModelDownloadStage.downloading || ModelDownloadStage.copying => 0,
      ModelDownloadStage.verifying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => 1,
      ModelDownloadStage.initializing => 2,
      ModelDownloadStage.completed => 3,
      ModelDownloadStage.failed ||
      ModelDownloadStage.cancelled => lastActiveStep,
    };

    final statusLabel = isLocalImport
        ? switch (stage) {
            ModelDownloadStage.copying => s.modelImportCopyingLabel,
            ModelDownloadStage.verifying => s.modelImportVerifyingLabel,
            ModelDownloadStage.extracting ||
            ModelDownloadStage.installing => s.modelImportInstallingLabel,
            ModelDownloadStage.initializing => s.modelImportInitializingLabel,
            ModelDownloadStage.completed => s.modelStageCompletedStatus,
            ModelDownloadStage.failed =>
              lastActiveStep >= 2
                  ? s.modelStageInitFailedStatus
                  : s.modelImportFailedStatus,
            ModelDownloadStage.cancelled => s.modelImportCancelledStatus,
            ModelDownloadStage.downloading => s.modelImportingLabel,
          }
        : switch (stage) {
            ModelDownloadStage.downloading ||
            ModelDownloadStage.copying => s.modelStageDownloadingStatus,
            ModelDownloadStage.verifying => s.modelStageVerifyingStatus,
            ModelDownloadStage.extracting ||
            ModelDownloadStage.installing => s.modelStageExtractingStatus,
            ModelDownloadStage.initializing => s.modelStageInitializingStatus,
            ModelDownloadStage.completed => s.modelStageCompletedStatus,
            ModelDownloadStage.failed =>
              lastActiveStep >= 2
                  ? s.modelStageInitFailedStatus
                  : s.modelStageFailedStatus,
            ModelDownloadStage.cancelled => s.modelStageCancelledStatus,
          };

    final progressValue = switch (stage) {
      ModelDownloadStage.downloading ||
      ModelDownloadStage.copying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => progress > 0 ? progress.clamp(0.0, 1.0) : null,
      ModelDownloadStage.verifying =>
        isLocalImport && progress > 0 ? progress.clamp(0.0, 1.0) : null,
      ModelDownloadStage.initializing => null,
      ModelDownloadStage.completed => 1.0,
      ModelDownloadStage.failed =>
        lastActiveStep >= 2 ? 1.0 : progress.clamp(0.0, 1.0),
      ModelDownloadStage.cancelled => progress.clamp(0.0, 1.0),
    };

    final showCancel =
        stage == ModelDownloadStage.downloading ||
        stage == ModelDownloadStage.copying ||
        stage == ModelDownloadStage.verifying ||
        stage == ModelDownloadStage.extracting ||
        stage == ModelDownloadStage.installing;

    final fileCountLabel =
        isLocalImport &&
            totalFiles != null &&
            totalFiles! > 1 &&
            currentFileIndex != null &&
            currentFileIndex! > 0
        ? '$currentFileIndex/$totalFiles'
        : '';

    final pctText = switch (stage) {
      ModelDownloadStage.downloading =>
        (totalBytes > 0 || progress > 0 || processedBytes == 0)
            ? '${(progress * 100).round()}%'
            : '',
      ModelDownloadStage.copying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing =>
        (!isLocalImport || progress > 0)
            ? '${(progress * 100).round()}%'
            : '',
      ModelDownloadStage.verifying =>
        (isLocalImport && progress > 0) ? '${(progress * 100).round()}%' : '',
      ModelDownloadStage.completed => '100%',
      ModelDownloadStage.initializing ||
      ModelDownloadStage.cancelled ||
      ModelDownloadStage.failed => '',
    };

    final bytePair = switch (stage) {
      ModelDownloadStage.downloading ||
      ModelDownloadStage.copying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => _formatBytePair(
        processedBytes,
        totalBytes,
      ),
      ModelDownloadStage.verifying =>
        isLocalImport ? _formatBytePair(processedBytes, totalBytes) : '',
      ModelDownloadStage.initializing ||
      ModelDownloadStage.completed ||
      ModelDownloadStage.cancelled ||
      ModelDownloadStage.failed => '',
    };

    final speedText =
        !isLocalImport && stage == ModelDownloadStage.downloading
        ? _formatTransferSpeed(bytesPerSecond)
        : '';

    final downloadTelemetry = [
      if (pctText.isNotEmpty) pctText,
      if (bytePair.isNotEmpty) bytePair,
      if (speedText.isNotEmpty) speedText,
    ].join(' · ');

    final stepLabels = isLocalImport
        ? [
            s.modelImportStageRead,
            s.modelImportStageVerifyExtract,
            s.modelStageInit,
          ]
        : [
            s.modelStageDownload,
            s.modelStageExtractVerify,
            s.modelStageInit,
          ];

    final stageBarKey = isLocalImport
        ? const Key('model_import_stage_bar')
        : const Key('model_download_stage_bar');
    final progressKey = isLocalImport
        ? const Key('model_import_progress_bar')
        : const Key('model_download_progress');
    final cancelKey = isLocalImport
        ? const Key('model_cancel_import_btn')
        : const Key('model_cancel_download_btn');
    final cancelLabel = isLocalImport
        ? s.modelCancelImportBtn
        : s.modelCancelDownloadBtn;

    final content = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Divider(height: 1, thickness: 0.8, color: hairline),
        const SizedBox(height: 12),
        ModelDownloadStageBar(
          key: stageBarKey,
          labels: stepLabels,
          activeStep: activeStep,
          palette: pal,
          hairline: hairline,
        ),
        const SizedBox(height: 10),
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          runSpacing: 2,
          children: [
            Text(
              fileCountLabel.isEmpty
                  ? statusLabel
                  : '$statusLabel · $fileCountLabel',
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 12.5,
                fontWeight: FontWeight.w500,
              ),
            ),
            if (isLocalImport) ...[
              if (pctText.isNotEmpty || bytePair.isNotEmpty)
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (pctText.isNotEmpty)
                      Text(
                        pctText,
                        key: const Key('model_import_progress_percent'),
                        style: TextStyle(
                          color: pal.ink,
                          fontSize: 12,
                          fontWeight: FontWeight.w500,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    if (pctText.isNotEmpty && bytePair.isNotEmpty)
                      Text(
                        ' · ',
                        style: TextStyle(
                          color: pal.inkSecondary.withValues(alpha: 0.65),
                          fontSize: 12,
                        ),
                      ),
                    if (bytePair.isNotEmpty)
                      Text(
                        bytePair,
                        key: const Key('model_import_progress_bytes'),
                        style: TextStyle(
                          color: pal.inkSecondary,
                          fontSize: 12,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                  ],
                ),
            ] else if (downloadTelemetry.isNotEmpty)
              Text(
                downloadTelemetry,
                key: const Key('model_download_telemetry'),
                style: TextStyle(
                  color: pal.ink,
                  fontSize: 12,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
          ],
        ),
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(2),
          child: LinearProgressIndicator(
            key: progressKey,
            value: progressValue,
            minHeight: 3,
            backgroundColor: hairline,
            color: pal.accent,
          ),
        ),
        if (showCancel) ...[
          const SizedBox(height: 6),
          TextButton(
            key: cancelKey,
            onPressed: cancelling ? null : onCancel,
            child: Text(
              cancelLabel,
              style: TextStyle(color: pal.inkSecondary),
            ),
          ),
        ] else
          const SizedBox(height: 10),
      ],
    );

    if (isLocalImport) {
      return KeyedSubtree(
        key: const Key('model_import_progress_strip'),
        child: content,
      );
    }
    return content;
  }
}

/// Thin wrapper kept for local-import callers; renders [ModelTransferProgressFooter].
class ModelImportProgressStrip extends StatelessWidget {
  const ModelImportProgressStrip({
    super.key,
    required this.stage,
    required this.progress,
    required this.pal,
    required this.hairline,
    this.processedBytes = 0,
    this.totalBytes = -1,
    this.currentFileIndex,
    this.totalFiles,
    this.cancelling = false,
    this.onCancel,
  });

  final ModelDownloadStage stage;
  final double? progress;
  final int processedBytes;
  final int totalBytes;
  final int? currentFileIndex;
  final int? totalFiles;
  final bool cancelling;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback? onCancel;

  @override
  Widget build(BuildContext context) {
    final lastActiveStep = switch (stage) {
      ModelDownloadStage.copying || ModelDownloadStage.downloading => 0,
      ModelDownloadStage.verifying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => 1,
      ModelDownloadStage.initializing => 2,
      _ => 0,
    };
    return ModelTransferProgressFooter(
      isLocalImport: true,
      stage: stage,
      lastActiveStep: lastActiveStep,
      progress: progress ?? 0.0,
      processedBytes: processedBytes,
      totalBytes: totalBytes,
      bytesPerSecond: 0,
      currentFileIndex: currentFileIndex,
      totalFiles: totalFiles,
      cancelling: cancelling,
      pal: pal,
      hairline: hairline,
      onCancel: onCancel ?? () {},
    );
  }
}

/// Multi-stage download progress panel with telemetry and cancel action.
class ModelDownloadProgressFooter extends StatelessWidget {
  const ModelDownloadProgressFooter({
    super.key,
    required this.stage,
    required this.lastActiveStep,
    required this.progress,
    required this.downloadedBytes,
    required this.totalBytes,
    required this.bytesPerSecond,
    required this.cancelling,
    required this.pal,
    required this.hairline,
    required this.onCancel,
  });

  final ModelDownloadStage stage;
  final int lastActiveStep;
  final double progress;
  final int downloadedBytes;
  final int totalBytes;
  final int bytesPerSecond;
  final bool cancelling;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    return ModelTransferProgressFooter(
      isLocalImport: false,
      stage: stage,
      lastActiveStep: lastActiveStep,
      progress: progress,
      processedBytes: downloadedBytes,
      totalBytes: totalBytes,
      bytesPerSecond: bytesPerSecond,
      cancelling: cancelling,
      pal: pal,
      hairline: hairline,
      onCancel: onCancel,
    );
  }
}

class ModelDownloadStageBar extends StatelessWidget {
  const ModelDownloadStageBar({
    super.key,
    required this.labels,
    required this.activeStep,
    required this.palette,
    required this.hairline,
  });

  final List<String> labels;
  final int activeStep;
  final MorandiPalette palette;
  final Color hairline;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        for (var i = 0; i < labels.length; i++) ...[
          if (i > 0)
            Container(
              width: 14,
              height: 0.8,
              margin: const EdgeInsets.symmetric(horizontal: 5),
              color: i <= activeStep
                  ? palette.accent.withValues(alpha: 0.55)
                  : hairline,
            ),
          Flexible(
            flex: labels[i].length.clamp(4, 24),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              alignment: i == 0
                  ? Alignment.centerLeft
                  : (i == labels.length - 1
                        ? Alignment.centerRight
                        : Alignment.center),
              child: _buildStep(i),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildStep(int index) {
    final completed = index < activeStep;
    final active = index == activeStep;
    final indicator = completed
        ? Icon(
            Icons.check_circle_rounded,
            size: 13,
            color: palette.accent,
          )
        : Container(
            width: active ? 8 : 7,
            height: active ? 8 : 7,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: active ? palette.accent : Colors.transparent,
              border: active
                  ? null
                  : Border.all(
                      color: palette.inkSecondary.withValues(alpha: 0.42),
                      width: 1.1,
                    ),
            ),
          );
    final labelColor = active
        ? palette.ink
        : (completed
              ? palette.inkSecondary
              : palette.inkSecondary.withValues(alpha: 0.55));
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        indicator,
        const SizedBox(width: 4),
        Text(
          labels[index],
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: labelColor,
            fontSize: 11.5,
            fontWeight: active ? FontWeight.w600 : FontWeight.w400,
          ),
        ),
      ],
    );
  }
}

class ModelModalityGlyph extends StatelessWidget {
  const ModelModalityGlyph({
    super.key,
    required this.isMusic,
    required this.pal,
    this.selected = false,
    this.muted = false,
    this.incompatible = false,
  });

  final bool isMusic;
  final MorandiPalette pal;
  final bool selected;
  final bool muted;
  final bool incompatible;

  @override
  Widget build(BuildContext context) {
    final bg = incompatible
        ? pal.ink.withValues(alpha: 0.05)
        : selected
        ? pal.accent.withValues(alpha: 0.14)
        : muted
        ? pal.ink.withValues(alpha: 0.04)
        : pal.ink.withValues(alpha: 0.06);
    final fg = incompatible
        ? pal.inkSecondary.withValues(alpha: 0.72)
        : selected
        ? pal.accent
        : muted
        ? pal.inkSecondary.withValues(alpha: 0.42)
        : pal.inkSecondary;

    return Container(
      width: 30,
      height: 30,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(8),
      ),
      child: incompatible
          ? Icon(Icons.error_outline_rounded, size: 17, color: fg)
          : PlayerIcon(
              isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast,
              key: Key(
                isMusic
                    ? 'model_modality_icon_music'
                    : 'model_modality_icon_tts',
              ),
              size: 17,
              color: fg,
            ),
    );
  }
}

class ModelRadioDot extends StatelessWidget {
  const ModelRadioDot({
    super.key,
    required this.selected,
    required this.accent,
    required this.ink,
  });

  final bool selected;
  final Color accent;
  final Color ink;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 19,
      height: 19,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        border: Border.all(
          color: selected ? accent : ink.withValues(alpha: 0.36),
          width: selected ? 1.8 : 1.3,
        ),
      ),
      child: selected
          ? Container(
              width: 9,
              height: 9,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: accent,
              ),
            )
          : null,
    );
  }
}
