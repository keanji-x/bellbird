import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'model_selection_controller.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_benchmark.dart';
import '../../core/capabilities/model_capabilities.dart';
import 'model_catalog.dart';
import 'model_identity.dart';
import '../../core/platform/models/model_guide_info.dart';
import '../../core/platform/voice_models.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import 'model_selection_cards.dart';
import '../../core/design/player_symbol.dart';

export 'model_selection_controller.dart'
    show resolveCatalogTargetForDevice;

/// Callback injected by the shell to open the benchmark page without coupling
/// `features/models/` directly to `features/diagnostics/`.
typedef OpenBenchmarkCallback = Future<void> Function({
  required String modelName,
  required String modelSourceKey,
  required EngineStatus engineStatus,
  required DeviceModelGuideInfo guide,
  ModelBenchmarkRecord? initialRecord,
  String? initialTargetLocalFileStamp,
  Future<void> Function()? onModelChanged,
});

typedef RequestModelSwitchCallback = void Function({
  required String fileName,
  required ModelModality? targetModality,
  required String? targetModelLabel,
});

/// Formats a [ModelFeedback] event into its localized snackbar copy.
String formatModelFeedbackMessage(ModelFeedback feedback, AppStrings s) =>
    switch (feedback.kind) {
      ModelFeedbackKind.downloadSuccess => s.modelDownloadSuccessSnack,
      ModelFeedbackKind.updateSuccess => s.modelUpdateSuccessSnack,
      ModelFeedbackKind.selectedRestart => s.modelSelectedRestartSnack,
      ModelFeedbackKind.savedNeedsRestart => s.modelSavedNeedsRestartSnack,
      ModelFeedbackKind.selectedActive => s.modelSelectedActiveSnack,
      ModelFeedbackKind.selectFailed => s.modelSelectFailedSnack,
      ModelFeedbackKind.deleted => s.modelDeletedSnack,
      ModelFeedbackKind.deleteFailed => s.modelDeleteFailedSnack,
      ModelFeedbackKind.importSuccess => s.modelImportSuccessSnack(feedback.count),
      ModelFeedbackKind.errorMessage =>
        s.modelErrorMessage(feedback.code, isImport: feedback.isImport),
      ModelFeedbackKind.versionUnknown => s.modelVersionUnknownNotice,
      ModelFeedbackKind.updateRequired => s.modelUpdateRequiredNotice,
      ModelFeedbackKind.sourceUnpublished => s.modelSourceUnpublishedNotice,
    };

/// v4 cardless functionalist model selection page.
///
/// Serves both:
/// - **Onboarding mode** (`onboarding: true`): full-screen entry when no model
///   is ready (no `VoiceHeader`, no dead `PlayerControls`).
/// - **Manage mode** (`onboarding: false`): opened from `ReadingSettingsSheet`
///   to view/select installed local models, import `.qtts` folders, or acquire models.
class ModelSelectionPage extends StatefulWidget {
  const ModelSelectionPage({
    super.key,
    required this.bridge,
    required this.palette,
    required this.guide,
    required this.engineStatus,
    this.store,
    this.onboarding = true,
    this.rechecking = false,
    this.onRecheck,
    this.onModelReady,
    this.onOpenSettings,
    this.onOpenBenchmark,
    this.onRequestModelSwitch,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final DeviceModelGuideInfo guide;
  final EngineStatus engineStatus;
  final ModelStoreController? store;
  final bool onboarding;
  final bool rechecking;
  final Future<void> Function()? onRecheck;
  final Future<void> Function()? onModelReady;
  final VoidCallback? onOpenSettings;
  final OpenBenchmarkCallback? onOpenBenchmark;
  final RequestModelSwitchCallback? onRequestModelSwitch;

  @override
  State<ModelSelectionPage> createState() => _ModelSelectionPageState();

  /// Resets cross-instance download tracking caches for isolated widget tests.
  @visibleForTesting
  static void resetDownloadTrackingForTest() {
    // ignore: invalid_use_of_visible_for_testing_member
    ModelSelectionController.resetDownloadTrackingForTest();
  }
}

class _ModelSelectionPageState extends State<ModelSelectionPage> {
  late final ModelSelectionController _controller;
  bool _poppedOnActivation = false;

  @override
  void initState() {
    super.initState();
    _controller = ModelSelectionController(
      bridge: widget.bridge,
      store: widget.store,
      guide: widget.guide,
      engineStatus: widget.engineStatus,
      onboarding: widget.onboarding,
      onModelReady: widget.onModelReady,
      onFeedback: _handleFeedback,
    )..start();
  }

  @override
  void didUpdateWidget(covariant ModelSelectionPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.store, oldWidget.store)) {
      _controller.updateStore(
        widget.store,
        bridge: widget.bridge,
        guide: widget.guide,
        engineStatus: widget.engineStatus,
      );
    } else if (!identical(widget.bridge, oldWidget.bridge)) {
      _controller.updateBridge(widget.bridge);
    }
    if (widget.onboarding != oldWidget.onboarding) {
      _controller.updateWidgetConfig(onboarding: widget.onboarding);
    }
    _controller.updateOnModelReady(widget.onModelReady);
    if (widget.guide != oldWidget.guide) {
      _controller.updateGuide(widget.guide);
    }
    if (widget.engineStatus != oldWidget.engineStatus) {
      _controller.updateEngineStatus(widget.engineStatus);
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final autoSource = AppStrings.of(context).isZh
        ? ModelSource.cn
        : ModelSource.intl;
    _controller.syncAutoSource(autoSource);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  void _handleFeedback(ModelFeedback feedback) {
    if (!mounted) return;
    _showSnack(formatModelFeedbackMessage(feedback, AppStrings.of(context)));
    if (!widget.onboarding &&
        !_poppedOnActivation &&
        feedback.activatedModel &&
        identical(feedback.origin, _controller.origin) &&
        (ModalRoute.of(context)?.isCurrent == true) &&
        Navigator.of(context).canPop()) {
      _poppedOnActivation = true;
      Navigator.of(context).pop();
    }
  }

  String _entryName(ModelCatalogEntry entry, AppStrings s) {
    if (entry.isComingSoonMusicPlaceholder) return s.modelCapMusicGen;
    return entry.name;
  }

  bool _isMusicEntry(ModelCatalogEntry? entry) =>
      entry != null &&
      entry.capabilities.contains(ModelCapability.musicGeneration);

  bool _isMusicInstalledItem(InstalledLocalModel item) {
    final match = _controller.catalogEntryForInstalledItem(item);
    if (match != null) return _isMusicEntry(match);
    if (item.matchesActiveEngine(_controller.engineStatus)) {
      return ModelModality.fromRaw(_controller.engineStatus.modality) ==
          ModelModality.music;
    }
    return false;
  }

  String _installedDisplayName(InstalledLocalModel item, AppStrings s) {
    if (!item.isBbpack) return item.fileName;
    final match = _controller.catalogEntryForInstalledItem(item);
    return match != null ? _entryName(match, s) : item.packId!;
  }

  String _capabilitiesLabel(ModelCatalogEntry entry, AppStrings s) {
    final labels = <String>[];
    if (entry.languages.isNotEmpty) {
      labels.add(s.modelLanguageCount(entry.languages.length));
    }
    for (final cap in entry.capabilities) {
      switch (cap) {
        case ModelCapability.voiceClone:
          labels.add(s.modelCapVoiceClone);
        case ModelCapability.musicGeneration:
          labels.add(s.modelCapMusicGen);
        case ModelCapability.tts:
        case ModelCapability.unknown:
          break;
      }
    }
    return labels.join(' · ');
  }

  String _benchmarkActionLabel(ModelBenchmarkRecord? record, AppStrings s) {
    if (record == null) return s.benchmarkTriggerAction;
    return 'RTF ${record.rtf.toStringAsFixed(3)}';
  }

  String _supportedDevicesUrl(AppStrings s) {
    final lang = s.isZh ? 'zh' : 'en';
    return 'https://keanji-x.github.io/bellbird/download.html?lang=$lang';
  }

  Future<void> _openUrlOrCopy(String url) async {
    final opened = await widget.bridge.openExternalUrl(url);
    if (!mounted) return;
    if (!opened) {
      await Clipboard.setData(ClipboardData(text: url));
      if (!mounted) return;
      _showSnack(AppStrings.of(context).chipLinkCopiedSnack);
    }
  }

  Future<void> _copySanitizedHardware(AppStrings s) async {
    final summary = _controller.guide.sanitizedHardwareSummary();
    await Clipboard.setData(ClipboardData(text: summary));
    if (!mounted) return;
    _showSnack(s.chipHardwareCopiedSnack);
  }

  Future<void> _openBenchmark({
    required String modelName,
    required String modelSourceKey,
    ModelBenchmarkRecord? initialRecord,
    String? initialTargetLocalFileStamp,
  }) async {
    final openBenchmark = widget.onOpenBenchmark;
    if (openBenchmark == null) return;
    await openBenchmark(
      modelName: modelName,
      modelSourceKey: modelSourceKey,
      engineStatus: _controller.engineStatus,
      guide: _controller.guide,
      initialRecord: initialRecord,
      initialTargetLocalFileStamp: initialTargetLocalFileStamp,
      onModelChanged: _controller.notifyEngineChanged,
    );
    if (!mounted) return;
    await Future.wait([
      _controller.refreshBenchmarks(),
      _controller.refreshEngineStatus(),
    ]);
  }

  String? _switchTargetLabel(InstalledLocalModel item, AppStrings s) {
    if (!item.isBbpack) return null;
    final match = _controller.catalogEntryForInstalledItem(item);
    if (match != null) return _entryName(match, s);
    final packId = item.packId?.trim() ?? '';
    return safePackIdPattern.hasMatch(packId) ? packId : null;
  }

  Future<void> _selectInstalledModel(
    InstalledLocalModel item, {
    required bool isActive,
  }) async {
    if (_controller.downloading ||
        _controller.importing ||
        _controller.switching ||
        !item.compatible) {
      return;
    }
    HapticFeedback.selectionClick();
    if (isActive) {
      if (!widget.onboarding &&
          !_poppedOnActivation &&
          Navigator.of(context).canPop()) {
        _poppedOnActivation = true;
        Navigator.of(context).pop();
      }
      return;
    }
    if (!widget.onboarding && widget.onRequestModelSwitch != null) {
      final targetModality = _isMusicInstalledItem(item)
          ? ModelModality.music
          : (_controller.catalogEntryForInstalledItem(item) != null
                ? ModelModality.tts
                : null);
      final targetModelLabel = _switchTargetLabel(item, AppStrings.of(context));
      widget.onRequestModelSwitch!(
        fileName: item.fileName,
        targetModality: targetModality,
        targetModelLabel: targetModelLabel,
      );
      return;
    }
    await _controller.selectInstalledModel(item.fileName);
  }

  Future<void> _confirmAndDeleteModel(
    InstalledLocalModel item, {
    required bool isActive,
  }) async {
    if (_controller.downloading || _controller.importing || _controller.switching) {
      return;
    }
    final s = AppStrings.of(context);
    final displayName = _installedDisplayName(item, s);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(s.modelDeleteConfirmTitle),
        content: Text(
          isActive
              ? '${s.modelDeleteConfirmBody(displayName)}\n\n${s.modelDeleteActiveWarning}'
              : s.modelDeleteConfirmBody(displayName),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(false),
            child: Text(MaterialLocalizations.of(ctx).cancelButtonLabel),
          ),
          TextButton(
            key: const Key('confirm_delete_model_btn'),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: Text(s.modelDeleteConfirmBtn),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    await _controller.deleteInstalledModel(item);
  }

  void _selectSource(ModelSource next) {
    if (_controller.source == next) return;
    HapticFeedback.selectionClick();
    _controller.selectSource(next);
  }

  Future<void> _handlePrimaryAction() async {
    if (_controller.downloading || _controller.importing || _controller.switching) {
      return;
    }
    HapticFeedback.selectionClick();
    await _controller.handlePrimaryAction();
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = pal.ink.withValues(alpha: 0.11);

    return ListenableBuilder(
      listenable: _controller,
      builder: (context, _) {
        final c = _controller;
        final visibleCatalog = c.visibleCatalogModels;
        final showInstalledSection =
            !widget.onboarding &&
            (c.installedLocal.isNotEmpty || c.hasExternalActiveRow);
        final showAvailableSection =
            widget.onboarding || visibleCatalog.isNotEmpty;
        final body = widget.onboarding && !c.isChipSupported
            ? ModelChipGuidanceBody(
                topBar: _buildTopBar(s, pal),
                guide: c.guide,
                pal: pal,
                hairline: hairline,
                onOpenSupportedDevices: () =>
                    _openUrlOrCopy(_supportedDevicesUrl(s)),
                onOpenDeviceReport: () =>
                    _openUrlOrCopy(DeviceModelGuideInfo.deviceReportIssueUrl),
                onOpenDetectRelease: () =>
                    _openUrlOrCopy(DeviceModelGuideInfo.detectApkReleaseUrl),
                onCopyHardware: () => _copySanitizedHardware(s),
              )
            : Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _buildTopBar(s, pal),
                  Expanded(
                    child: SingleChildScrollView(
                      padding: const EdgeInsets.fromLTRB(22, 8, 22, 16),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Text(
                            s.modelSelectTitle,
                            style: TextStyle(
                              color: pal.ink,
                              fontSize: 28,
                              fontWeight: FontWeight.w600,
                              letterSpacing: -0.6,
                              height: 1.15,
                            ),
                          ),
                          const SizedBox(height: 6),
                          Text(
                            widget.onboarding
                                ? s.modelSelectSubtitle
                                : s.modelManageSubtitle,
                            style: TextStyle(
                              color: pal.inkSecondary,
                              fontSize: 14,
                              height: 1.4,
                            ),
                          ),
                          const SizedBox(height: 22),
                          if (showInstalledSection) ...[
                            ModelSectionLabel(
                              label: s.modelInstalledSection,
                              pal: pal,
                            ),
                            const SizedBox(height: 4),
                            Divider(height: 1, thickness: 0.8, color: hairline),
                            ..._buildInstalledRows(s, pal, hairline),
                            if (showAvailableSection) const SizedBox(height: 24),
                          ],
                          if (showInstalledSection && showAvailableSection) ...[
                            ModelSectionLabel(
                              label: s.modelAvailableSection,
                              pal: pal,
                            ),
                            const SizedBox(height: 4),
                          ],
                          if (!widget.onboarding && !c.isChipSupported) ...[
                            if (!showAvailableSection && showInstalledSection)
                              const SizedBox(height: 24),
                            ModelManageChipNotice(
                              guide: c.guide,
                              pal: pal,
                              hairline: hairline,
                              onOpenSupportedDevices: () =>
                                  _openUrlOrCopy(_supportedDevicesUrl(s)),
                              onCopyHardware: () => _copySanitizedHardware(s),
                            ),
                            if (showAvailableSection) const SizedBox(height: 16),
                          ],
                          if (showAvailableSection) ...[
                            Divider(height: 1, thickness: 0.8, color: hairline),
                            for (final entry in visibleCatalog) ...[
                              _buildCatalogRow(entry, s, pal),
                              Divider(height: 1, thickness: 0.8, color: hairline),
                            ],
                          ],
                          if (widget.onboarding ||
                              c.manageShowAcquire ||
                              (c.hasAnyCachedAvailableUpdates &&
                                  c.isChipSupported)) ...[
                            const SizedBox(height: 24),
                            ModelSourceSelector(
                              source: widget.onboarding || c.manageShowAcquire
                                  ? c.source
                                  : c.effectiveOnlineSource,
                              showLocalOption:
                                  widget.onboarding || c.manageShowAcquire,
                              disabled:
                                  c.downloading || c.importing || c.switching,
                              pal: pal,
                              hairline: hairline,
                              onSelect: _selectSource,
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                  _buildFooter(s, pal, hairline),
                ],
              );

        if (widget.onboarding) {
          return KeyedSubtree(
            key: const Key('model_selection_page'),
            child: body,
          );
        }

        final overlayBrightness =
            pal.isLight ? Brightness.dark : Brightness.light;
        return AnnotatedRegion<SystemUiOverlayStyle>(
          value: SystemUiOverlayStyle(
            statusBarColor: Colors.transparent,
            statusBarIconBrightness: overlayBrightness,
            systemNavigationBarColor: Colors.transparent,
            systemNavigationBarIconBrightness: overlayBrightness,
          ),
          child: Scaffold(
            key: const Key('model_selection_page'),
            backgroundColor: pal.surfaceBottom,
            body: DecoratedBox(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: const Alignment(-0.4, -1),
                  end: const Alignment(0.1, 1),
                  colors: [pal.surfaceTop, pal.surfaceBottom],
                ),
              ),
              child: SafeArea(child: body),
            ),
          ),
        );
      },
    );
  }

  Widget _buildTopBar(AppStrings s, MorandiPalette pal) {
    final chip = _controller.chipBadgeText();
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 4),
      child: Row(
        children: [
          if (!widget.onboarding)
            IconButton(
              key: const Key('model_selection_back_btn'),
              tooltip: s.backTooltip,
              onPressed: () {
                if (_poppedOnActivation) return;
                _poppedOnActivation = true;
                Navigator.of(context).pop();
              },
              icon: PlayerIcon(PlayerSymbol.back, color: pal.ink, size: 18),
            )
          else
            Padding(
              padding: const EdgeInsets.only(left: 10),
              child: Text(
                'bellbird',
                style: TextStyle(
                  color: pal.ink,
                  fontSize: 17,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.2,
                ),
              ),
            ),
          const Spacer(),
          if (chip.isNotEmpty)
            Flexible(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6),
                child: Text(
                  chip,
                  key: const Key('model_chip_label'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.inkSecondary.withValues(alpha: 0.88),
                    fontSize: 12,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
            ),
          if (widget.onboarding && widget.onOpenSettings != null)
            IconButton(
              key: const Key('system_settings_btn'),
              tooltip: s.systemSettingsTooltip,
              onPressed: widget.onOpenSettings,
              icon: PlayerIcon(
                PlayerSymbol.settings,
                color: pal.inkSecondary,
                size: 20,
              ),
            ),
        ],
      ),
    );
  }

  List<Widget> _buildInstalledRows(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final c = _controller;
    final rows = <Widget>[];
    final activeName = c.engineStatus.modelName.trim();
    final selectedLocal = c.selectedLocalFileName;
    final showExternalActiveRow =
        c.hasExternalActiveRow || c.hasSupersededActiveBbpackRow;
    if (showExternalActiveRow) {
      final bench = c.benchmarkForModel(
        sourceKey: c.engineStatus.modelSourceKey,
        modelName: activeName,
      );
      final activeIsMusic =
          ModelModality.fromRaw(c.engineStatus.modality) == ModelModality.music;
      rows.add(
        ModelInstalledRow(
          rowKey: const Key('installed_active_pack_row'),
          benchmarkTriggerKey: const Key('model_bench_trigger'),
          title: activeName,
          subtitle: s.modelActiveTag,
          sizeLabel: '',
          selected: selectedLocal == null,
          isMusic: activeIsMusic,
          pal: pal,
          onTap: null,
          benchmarkActionLabel: widget.onOpenBenchmark == null
              ? null
              : _benchmarkActionLabel(bench, s),
          onBenchmarkTap: widget.onOpenBenchmark == null
              ? null
              : () => _openBenchmark(
                  modelName: activeName,
                  modelSourceKey: c.engineStatus.modelSourceKey,
                  initialRecord: bench,
                ),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    for (final item in c.installedLocal) {
      final isActive = item.matchesActiveEngine(c.engineStatus);
      final isSelected = selectedLocal != null
          ? item.fileName == selectedLocal
          : isActive;
      final bench = c.benchmarkForInstalledItem(item);
      final benchSourceKey = item.isBbpack
          ? (item.sourceKey?.trim() ?? '')
          : 'private_files';
      final subtitle = !item.compatible
          ? s.modelIncompatibleTag(item.incompatibleReason)
          : isActive
              ? s.modelActiveTag
              : (isSelected && c.engineStatus.ready
                    ? s.modelPendingRestartTag
                    : s.modelInstalledTag);
      final update = c.availableUpdateForInstalledItem(item);
      final updateSize =
          update != null ? formatModelSize(update.target.sizeBytes) : '';
      final updateMeta = update == null
          ? null
          : [update.remoteVersion, if (updateSize.isNotEmpty) updateSize]
                .join(' · ');
      final canUpdate =
          update != null &&
          c.source != ModelSource.local &&
          !c.downloading &&
          !c.importing &&
          !c.finalizingTransfer &&
          !c.switching &&
          c.isChipSupported;
      rows.add(
        ModelInstalledRow(
          rowKey: Key('installed_model_row_${item.fileName}'),
          benchmarkTriggerKey: isActive
              ? const Key('model_bench_trigger')
              : Key('model_bench_trigger_${item.fileName}'),
          deleteButtonKey: Key('delete_model_btn_${item.fileName}'),
          updateButtonKey: update != null
              ? Key('update_model_btn_${item.fileName}')
              : null,
          title: _installedDisplayName(item, s),
          subtitle: subtitle,
          sizeLabel: formatModelSize(item.sizeBytes),
          selected: isSelected,
          incompatible: !item.compatible,
          isMusic: _isMusicInstalledItem(item),
          pal: pal,
          onTap: item.compatible && !c.switching
              ? () => _selectInstalledModel(item, isActive: isActive)
              : null,
          benchmarkActionLabel:
              (item.compatible && widget.onOpenBenchmark != null)
              ? _benchmarkActionLabel(bench, s)
              : null,
          onBenchmarkTap: (item.compatible && widget.onOpenBenchmark != null)
              ? () => _openBenchmark(
                    modelName: item.effectiveModelName,
                    modelSourceKey: benchSourceKey,
                    initialRecord: bench,
                    initialTargetLocalFileStamp: item.localFileStamp,
                  )
              : null,
          updateActionLabel: update != null ? s.modelUpdateAction : null,
          updateMetaLabel: updateMeta,
          onUpdateTap: canUpdate
              ? () {
                  HapticFeedback.selectionClick();
                  unawaited(c.updateInstalledModel(item));
                }
              : null,
          deleteTooltip: s.modelDeleteTooltip,
          onDeleteTap: (c.downloading || c.importing || c.switching)
              ? null
              : () => _confirmAndDeleteModel(item, isActive: isActive),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    return rows;
  }

  Widget _buildCatalogRow(
    ModelCatalogEntry entry,
    AppStrings s,
    MorandiPalette pal,
  ) {
    final c = _controller;
    final isComingSoon = entry.status == ModelCatalogStatus.comingSoon;
    final isSelected = !isComingSoon && c.selectedModelId == entry.id;
    final showRadio = widget.onboarding || c.manageShowAcquire;
    final target = c.targetForDevice(entry);
    final displayBytes =
        (target != null && target.sizeBytes > 0) ? target.sizeBytes : entry.sizeBytes;
    return ModelCatalogRow(
      entryId: entry.id,
      displayName: _entryName(entry, s),
      sizeText: isComingSoon ? '' : formatModelSize(displayBytes),
      subtitle: isComingSoon ? s.modelComingSoon : _capabilitiesLabel(entry, s),
      isComingSoon: isComingSoon,
      isMusic: _isMusicEntry(entry),
      isSelected: isSelected,
      showSelectedHighlight: isSelected && showRadio,
      showRadio: showRadio,
      pal: pal,
      onTap: isComingSoon
          ? null
          : () {
              HapticFeedback.selectionClick();
              c.selectCatalogModel(entry.id);
            },
    );
  }

  Widget _buildFooter(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final c = _controller;
    final ctaLabel = switch (c.source) {
      ModelSource.cn => s.modelCtaCn,
      ModelSource.intl => s.modelCtaIntl,
      ModelSource.local => s.modelCtaLocal,
    };

    final showPrimaryCta = widget.onboarding || c.manageShowAcquire;
    final onlineBlockedByChip =
        c.source != ModelSource.local && !c.isChipSupported;
    final selectedTarget = c.targetForDevice(c.selectedEntry);
    final versionUnknown =
        c.source != ModelSource.local &&
        !onlineBlockedByChip &&
        c.isAppVersionUnknown(selectedTarget);
    final updateRequired =
        c.source != ModelSource.local &&
        !onlineBlockedByChip &&
        !versionUnknown &&
        c.isTargetAppUpdateRequired(selectedTarget);
    final sourceUnpublished =
        c.source != ModelSource.local &&
        !onlineBlockedByChip &&
        !versionUnknown &&
        !updateRequired &&
        c.resolveTargetDownloadUrl(selectedTarget, c.source) == null;
    final disablePrimaryCta =
        c.importing ||
        c.switching ||
        onlineBlockedByChip ||
        versionUnknown ||
        updateRequired ||
        sourceUnpublished;

    final activeTransfer = c.activeTransfer;

    return Padding(
      padding: const EdgeInsets.fromLTRB(22, 10, 22, 16),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (activeTransfer != null)
            ModelTransferProgressFooter(
              isLocalImport: activeTransfer.isLocalImport,
              stage: activeTransfer.stage,
              lastActiveStep: activeTransfer.lastActiveStep,
              progress: activeTransfer.progress,
              processedBytes: activeTransfer.processedBytes,
              totalBytes: activeTransfer.totalBytes,
              bytesPerSecond: activeTransfer.bytesPerSecond,
              currentFileIndex: activeTransfer.currentFileIndex,
              totalFiles: activeTransfer.totalFiles,
              cancelling: activeTransfer.cancelling,
              pal: pal,
              hairline: hairline,
              onCancel: c.cancelActiveTransfer,
            )
          else if (showPrimaryCta) ...[
            if (versionUnknown) ...[
              Text(
                s.modelVersionUnknownNotice,
                key: const Key('model_version_unknown_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton(
                  key: const Key('model_version_recheck_btn'),
                  onPressed: c.refreshGuide,
                  style: TextButton.styleFrom(
                    foregroundColor: pal.iconMuted,
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  child: Text(
                    s.modelVersionRecheckBtn,
                    style: const TextStyle(fontSize: 12.5),
                  ),
                ),
              ),
              const SizedBox(height: 6),
            ] else if (updateRequired) ...[
              Text(
                s.modelUpdateRequiredNotice,
                key: const Key('model_update_required_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 8),
            ] else if (sourceUnpublished) ...[
              Text(
                s.modelSourceUnpublishedNotice,
                key: const Key('model_source_unpublished_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 8),
            ],
            BraunPrimaryButton(
              palette: pal,
              buttonKey: const Key('model_primary_cta'),
              label: ctaLabel,
              enabled: !disablePrimaryCta,
              onPressed: disablePrimaryCta ? null : _handlePrimaryAction,
              secondaryLinkLabel: c.source == ModelSource.local
                  ? '${s.modelImportFolderSecondaryBtn} ›'
                  : null,
              secondaryLinkKey: c.source == ModelSource.local
                  ? const Key('model_import_folder_secondary_btn')
                  : null,
              onSecondaryLink: c.source == ModelSource.local && !c.switching
                  ? c.importFromFolder
                  : null,
            ),
          ] else ...[
            Divider(height: 1, thickness: 0.8, color: hairline),
            const SizedBox(height: 10),
            BraunPrimaryButton(
              palette: pal,
              buttonKey: const Key('model_manage_import_file_btn'),
              label: s.modelImportFileBtn,
              enabled: !c.switching,
              onPressed: c.switching ? null : c.importFromFile,
              secondaryLinkLabel: '${s.modelImportFolderBtn} ›',
              secondaryLinkKey: const Key('model_manage_import_btn'),
              onSecondaryLink: c.switching ? null : c.importFromFolder,
            ),
          ],
          if (widget.onboarding && widget.onRecheck != null) ...[
            const SizedBox(height: 6),
            TextButton(
              key: const Key('model_recheck_link'),
              onPressed: widget.rechecking ? null : () => widget.onRecheck!(),
              style: TextButton.styleFrom(
                foregroundColor: pal.inkSecondary,
                minimumSize: const Size(double.infinity, 36),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              child: Text(
                widget.rechecking
                    ? s.modelRecheckingLabel
                    : s.modelRecheckLink,
                style: const TextStyle(fontSize: 12.5),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
