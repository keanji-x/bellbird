import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/model_benchmark.dart';
import '../models/model_catalog.dart';
import '../models/model_guide_info.dart';
import '../models/voice_models.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import 'benchmark_page.dart';

enum _ModelSource { cn, intl, local }

const String _modelScopeCnRepoUrl = 'https://modelscope.cn/models/KeanjiX/bellbird';
const String _modelScopeCnResolveBase =
    'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/';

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
    this.onboarding = true,
    this.rechecking = false,
    this.onRecheck,
    this.onModelReady,
    this.onOpenSettings,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final DeviceModelGuideInfo guide;
  final EngineStatus engineStatus;
  final bool onboarding;
  final bool rechecking;
  final Future<void> Function()? onRecheck;
  final Future<void> Function()? onModelReady;
  final VoidCallback? onOpenSettings;

  @override
  State<ModelSelectionPage> createState() => _ModelSelectionPageState();
}

class _ModelSelectionPageState extends State<ModelSelectionPage> {
  static final ModelCatalog _seedCatalog = ModelCatalog(
    schemaVersion: 1,
    updatedAt: 'seed',
    models: [
      ModelCatalogEntry(
        id: 'voxcpm2',
        name: 'VoxCPM2 2.0B',
        sizeBytes: 1681376732,
        capabilities: const [ModelCapability.tts, ModelCapability.voiceClone],
        status: ModelCatalogStatus.available,
        targets: const {},
      ),
      ModelCatalogEntry(
        id: 'music_gen',
        name: '音乐生成',
        sizeBytes: 0,
        capabilities: const [ModelCapability.musicGeneration],
        status: ModelCatalogStatus.comingSoon,
        targets: const {},
      ),
    ],
  );

  ModelCatalog _bundledCatalog = _seedCatalog;
  ModelCatalog _catalog = _seedCatalog;
  final Map<_ModelSource, ModelCatalog> _remoteCatalogBySource = {};
  late DeviceModelGuideInfo _guide = widget.guide;
  List<InstalledLocalModel> _installedLocal = const [];
  Map<String, ModelBenchmarkRecord> _benchmarks = const {};
  String _selectedModelId = 'voxcpm2';
  String? _selectedLocalFileName;
  _ModelSource _source = _ModelSource.cn;
  bool _sourceExplicitlyChosen = false;
  bool _catalogRefreshed = false;
  int _catalogReqGen = 0;
  bool _importing = false;
  bool _downloading = false;
  bool _cancelling = false;
  int _downloadGen = 0;
  bool _manageShowAcquire = false;
  double _downloadProgress = 0.0;
  StreamSubscription<ModelDownloadProgress>? _downloadSub;

  @override
  void initState() {
    super.initState();
    final active = widget.engineStatus.modelName.trim();
    if (widget.engineStatus.ready &&
        widget.engineStatus.modelSourceKey == 'private_files' &&
        active.isNotEmpty) {
      _selectedLocalFileName = active;
    }
    _downloadSub = widget.bridge.modelDownloadEvents.listen(_onDownloadEvent);
    unawaited(_loadInitialData());
  }

  @override
  void didUpdateWidget(covariant ModelSelectionPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.guide != oldWidget.guide &&
        widget.guide.displaySocCode.isNotEmpty) {
      _guide = widget.guide;
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final autoSource = AppStrings.of(context).isZh
        ? _ModelSource.cn
        : _ModelSource.intl;
    if (!_sourceExplicitlyChosen) {
      final changed = _source != autoSource;
      _source = autoSource;
      if (_catalogRefreshed && changed) {
        _applyCatalog(_remoteCatalogBySource[_source] ?? _bundledCatalog);
        unawaited(_refreshRemoteCatalog());
        return;
      }
    }
    if (!_catalogRefreshed) {
      _catalogRefreshed = true;
      unawaited(_refreshRemoteCatalog());
    }
  }

  @override
  void dispose() {
    _downloadSub?.cancel();
    super.dispose();
  }

  void _onDownloadEvent(ModelDownloadProgress event) {
    // Never clear `_downloading` here; only the `downloadModel()` future owns
    // terminal busy-state reset to prevent premature re-entry / stale overwrites.
    if (!mounted || !_downloading) return;
    setState(() {
      _downloadProgress = event.progress;
    });
  }

  Future<void> _loadInitialData() async {
    await Future.wait([
      _loadBundledFallback(),
      _refreshInstalledLocal(),
      if (!widget.onboarding) _refreshBenchmarks(),
      if (!widget.onboarding && _guide.displaySocCode.isEmpty) _refreshGuide(),
    ]);
  }

  Future<void> _refreshBenchmarks() async {
    final records = await widget.bridge.getModelBenchmarks();
    if (!mounted) return;
    setState(() => _benchmarks = records);
  }

  ModelBenchmarkRecord? _benchmarkForModel({
    required String sourceKey,
    required String modelName,
  }) {
    final composite = ModelBenchmarkRecord.recordKey(sourceKey, modelName);
    return _benchmarks[composite];
  }

  String _benchmarkStatusLabel(ModelBenchmarkRecord? record, AppStrings s) {
    if (record == null) return s.benchmarkNotTested;
    final tierLabel = switch (record.tier) {
      BenchmarkTier.smooth => s.benchmarkTierSmooth,
      BenchmarkTier.marginal => s.benchmarkTierMarginal,
      BenchmarkTier.slow => s.benchmarkTierSlow,
    };
    return 'RTF ${record.rtf.toStringAsFixed(3)} · $tierLabel';
  }

  Future<void> _openBenchmark({
    required String modelName,
    required String modelSourceKey,
    ModelBenchmarkRecord? initialRecord,
  }) async {
    final langController = AppLanguageScope.maybeOf(context);
    final page = BenchmarkPage(
      bridge: widget.bridge,
      palette: widget.palette,
      engineStatus: widget.engineStatus,
      guide: _guide,
      initialModelName: modelName,
      initialModelSourceKey: modelSourceKey,
      initialRecord: initialRecord,
    );
    await Navigator.of(context).push<ModelBenchmarkRecord?>(
      MaterialPageRoute(
        builder: (_) => langController == null
            ? page
            : AppLanguageScope(controller: langController, child: page),
      ),
    );
    if (!mounted) return;
    await _refreshBenchmarks();
  }

  Future<void> _refreshGuide() async {
    final info = await widget.bridge.getDeviceModelGuideInfo();
    if (!mounted) return;
    setState(() => _guide = info);
  }

  Future<void> _loadBundledFallback() async {
    try {
      final raw = await rootBundle.loadString('assets/models.json');
      if (!mounted) return;
      final parsed = ModelCatalog.tryParseJson(raw);
      if (parsed != null) {
        _bundledCatalog = parsed;
        if (!_remoteCatalogBySource.containsKey(_source)) {
          _applyCatalog(parsed);
        }
      }
    } on Exception {
      // Retain compiled seed catalog if bundle read fails.
    }
  }

  Future<void> _refreshRemoteCatalog() async {
    if (_source == _ModelSource.local) {
      _catalogReqGen++;
      return;
    }
    final targetSource = _source;
    final gen = ++_catalogReqGen;
    final sourceKey = targetSource == _ModelSource.cn ? 'cn' : 'intl';
    final raw = await widget.bridge.fetchModelCatalog(source: sourceKey);
    if (!mounted || gen != _catalogReqGen) return;
    if (raw == null) {
      // Never bleed a previous source's remote catalog into a failed source.
      _applyCatalog(_remoteCatalogBySource[targetSource] ?? _bundledCatalog);
      return;
    }
    final parsed = ModelCatalog.tryParseJson(raw);
    if (parsed != null) {
      _remoteCatalogBySource[targetSource] = parsed;
      _applyCatalog(parsed);
    } else {
      _applyCatalog(_remoteCatalogBySource[targetSource] ?? _bundledCatalog);
    }
  }

  Future<void> _refreshInstalledLocal() async {
    final items = await widget.bridge.listInstalledLocalModels();
    if (!mounted) return;
    setState(() => _installedLocal = items);
  }

  void _applyCatalog(ModelCatalog next) {
    final available = next.models
        .where((m) => m.status == ModelCatalogStatus.available)
        .toList(growable: false);
    setState(() {
      _catalog = next;
      if (available.isNotEmpty &&
          !available.any((m) => m.id == _selectedModelId)) {
        _selectedModelId = available.first.id;
      }
    });
  }

  void _selectSource(_ModelSource next) {
    if (_source == next) return;
    HapticFeedback.selectionClick();
    final fallbackCatalog = next == _ModelSource.local
        ? _bundledCatalog
        : (_remoteCatalogBySource[next] ?? _bundledCatalog);
    setState(() {
      _source = next;
      _sourceExplicitlyChosen = true;
    });
    _applyCatalog(fallbackCatalog);
    if (next == _ModelSource.local) {
      // Invalidate any in-flight remote catalog response.
      _catalogReqGen++;
    } else {
      unawaited(_refreshRemoteCatalog());
    }
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  ModelCatalogEntry? get _selectedEntry {
    for (final entry in _catalog.models) {
      if (entry.id == _selectedModelId &&
          entry.status == ModelCatalogStatus.available) {
        return entry;
      }
    }
    return null;
  }

  ModelTargetArtifact? _targetForDevice(ModelCatalogEntry? entry) {
    if (entry == null) return null;
    final arch = _guide.hexagonArch.trim();
    if (arch.isNotEmpty && entry.targets.containsKey(arch)) {
      return entry.targets[arch];
    }
    return null;
  }

  Future<void> _selectInstalledModel(String fileName) async {
    if (_downloading || _importing) return;
    HapticFeedback.selectionClick();
    final res = await widget.bridge.selectLocalModel(fileName: fileName);
    if (!mounted) return;
    final s = AppStrings.of(context);
    if (!res.ok) {
      _showSnack(s.modelSelectFailedSnack);
      return;
    }
    setState(() {
      _selectedLocalFileName = res.selectedFileName ?? fileName;
    });
    if (res.requiresRestart) {
      _showSnack(s.modelSelectedRestartSnack);
    } else if (res.initialized) {
      _showSnack(s.modelSelectedActiveSnack);
      await widget.onModelReady?.call();
    } else {
      _showSnack(s.modelSavedNeedsRestartSnack);
    }
  }

  Future<void> _handlePrimaryAction() async {
    if (_downloading || _importing) return;
    HapticFeedback.selectionClick();
    if (_source == _ModelSource.local) {
      await _importFromFolder();
      return;
    }

    final target = _targetForDevice(_selectedEntry);
    String url;
    String fileName = '';
    String sha256 = '';

    if (_source == _ModelSource.cn) {
      if (target != null && target.cnPath.isNotEmpty) {
        url = '$_modelScopeCnResolveBase${target.cnPath}';
        fileName = target.fileName;
        sha256 = target.sha256;
      } else {
        url = _modelScopeCnRepoUrl;
      }
    } else {
      if (target != null && target.intlUrl.isNotEmpty) {
        url = target.intlUrl;
        fileName = target.fileName;
        sha256 = target.sha256;
      } else {
        url = _guide.downloadUrl;
      }
    }

    if (fileName.toLowerCase().endsWith('.qtts') && sha256.isNotEmpty) {
      await _downloadQtts(url: url, fileName: fileName, expectedSha256: sha256);
    } else {
      await _openBrowserHandoff(url);
    }
  }

  Future<void> _downloadQtts({
    required String url,
    required String fileName,
    required String expectedSha256,
  }) async {
    final gen = ++_downloadGen;
    setState(() {
      _downloading = true;
      _cancelling = false;
      _downloadProgress = 0.0;
    });
    try {
      final res = await widget.bridge.downloadModel(
        url: url,
        fileName: fileName,
        expectedSha256: expectedSha256,
      );
      if (!mounted || gen != _downloadGen) return;
      if (res.code == 'UNSUPPORTED_FORMAT') {
        await _openBrowserHandoff(url);
        return;
      }
      final s = AppStrings.of(context);
      if (res.ok) {
        setState(() => _downloadProgress = 1.0);
        await _refreshInstalledLocal();
        if (!mounted || gen != _downloadGen) return;
        if (res.initialized) {
          _showSnack(s.modelDownloadSuccessSnack);
          await widget.onModelReady?.call();
        } else {
          _showSnack(s.modelSavedNeedsRestartSnack);
        }
        return;
      }
      if (res.code == 'CANCELLED') return;
      _showSnack(s.modelDownloadFailedSnack);
    } finally {
      if (mounted && gen == _downloadGen) {
        setState(() {
          _downloading = false;
          _cancelling = false;
        });
      }
    }
  }

  Future<void> _cancelDownload() async {
    if (!_downloading || _cancelling) return;
    setState(() => _cancelling = true);
    await widget.bridge.cancelModelDownload();
  }

  Future<void> _openBrowserHandoff(String url) async {
    final opened = await widget.bridge.openExternalUrl(url);
    if (!mounted) return;
    if (!opened) {
      await Clipboard.setData(ClipboardData(text: url));
      if (!mounted) return;
      _showSnack(AppStrings.of(context).modelGuideBrowserFallbackSnack);
    }
  }

  Future<void> _importFromFolder() async {
    setState(() => _importing = true);
    try {
      final res = await widget.bridge.importModelFolder();
      if (!mounted) return;
      final s = AppStrings.of(context);
      if (res.ok) {
        await _refreshInstalledLocal();
        if (!mounted) return;
        if (res.initialized) {
          _showSnack(s.modelImportSuccessSnack(res.importedFiles.length));
          await widget.onModelReady?.call();
        } else {
          _showSnack(s.modelSavedNeedsRestartSnack);
        }
        return;
      }
      if (res.code == 'CANCELLED') return;
      if (res.code == 'NO_QTTS_FOUND') {
        _showSnack(s.modelImportEmptySnack);
      } else {
        _showSnack(s.modelImportFailedSnack);
      }
    } finally {
      if (mounted) {
        setState(() => _importing = false);
      }
    }
  }

  String _formatSize(int bytes) {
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

  String _entryName(ModelCatalogEntry entry, AppStrings s) {
    if (entry.id == 'music_gen') return s.modelCapMusicGen;
    return entry.name;
  }

  String _capabilitiesLabel(ModelCatalogEntry entry, AppStrings s) {
    final labels = <String>[];
    for (final cap in entry.capabilities) {
      switch (cap) {
        case ModelCapability.tts:
          labels.add(s.modelCapTts);
        case ModelCapability.voiceClone:
          labels.add(s.modelCapVoiceClone);
        case ModelCapability.musicGeneration:
        case ModelCapability.unknown:
          break;
      }
    }
    return labels.join(' · ');
  }

  String _chipBadgeText() {
    final code = _guide.displaySocCode.trim();
    final arch = _guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = pal.ink.withValues(alpha: 0.11);
    final body = Column(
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
                if (!widget.onboarding &&
                    (_installedLocal.isNotEmpty ||
                        widget.engineStatus.ready)) ...[
                  _buildSectionLabel(s.modelInstalledSection, pal),
                  const SizedBox(height: 4),
                  Divider(height: 1, thickness: 0.8, color: hairline),
                  ..._buildInstalledRows(s, pal, hairline),
                  const SizedBox(height: 24),
                  _buildSectionLabel(s.modelAvailableSection, pal),
                  const SizedBox(height: 4),
                ],
                Divider(height: 1, thickness: 0.8, color: hairline),
                for (final entry in _catalog.models) ...[
                  _buildCatalogRow(entry, s, pal),
                  Divider(height: 1, thickness: 0.8, color: hairline),
                ],
                if (widget.onboarding || _manageShowAcquire) ...[
                  const SizedBox(height: 24),
                  _buildSourceSection(s, pal, hairline),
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

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: const SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: Brightness.light,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: Brightness.light,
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
  }

  Widget _buildTopBar(AppStrings s, MorandiPalette pal) {
    final chip = _chipBadgeText();
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 4),
      child: Row(
        children: [
          if (!widget.onboarding)
            IconButton(
              key: const Key('model_selection_back_btn'),
              tooltip: s.backTooltip,
              onPressed: () => Navigator.of(context).pop(),
              icon: Icon(Icons.arrow_back_ios_new_rounded, color: pal.ink, size: 18),
            )
          else
            Padding(
              padding: const EdgeInsets.only(left: 10),
              child: Text(
                'Bellbird',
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
              icon: Icon(
                Icons.tune_rounded,
                color: pal.inkSecondary,
                size: 20,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildSectionLabel(String label, MorandiPalette pal) {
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

  List<Widget> _buildInstalledRows(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final rows = <Widget>[];
    final activeName = widget.engineStatus.modelName.trim();
    final isPrivateLocalActive =
        widget.engineStatus.ready &&
        widget.engineStatus.modelSourceKey == 'private_files';
    final selectedLocal = _selectedLocalFileName;
    final showExternalActiveRow =
        widget.engineStatus.ready &&
        activeName.isNotEmpty &&
        (!isPrivateLocalActive ||
            !_installedLocal.any((item) => item.fileName == activeName));
    if (showExternalActiveRow) {
      final bench = _benchmarkForModel(
        sourceKey: widget.engineStatus.modelSourceKey,
        modelName: activeName,
      );
      rows.add(
        _buildInstalledRow(
          rowKey: const Key('installed_active_pack_row'),
          benchmarkTriggerKey: const Key('model_bench_trigger'),
          title: activeName,
          subtitle: s.modelActiveTag,
          benchmarkStatus: _benchmarkStatusLabel(bench, s),
          sizeLabel: '',
          selected: selectedLocal == null,
          pal: pal,
          onTap: null,
          benchmarkActionLabel: s.benchmarkTriggerAction,
          onBenchmarkTap: () => _openBenchmark(
            modelName: activeName,
            modelSourceKey: widget.engineStatus.modelSourceKey,
            initialRecord: bench,
          ),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    for (final item in _installedLocal) {
      final isActive = isPrivateLocalActive && item.fileName == activeName;
      final isSelected = selectedLocal != null
          ? item.fileName == selectedLocal
          : isActive;
      final bench = _benchmarkForModel(
        sourceKey: 'private_files',
        modelName: item.fileName,
      );
      final subtitle = isActive
          ? s.modelActiveTag
          : (isSelected && widget.engineStatus.ready
                ? s.modelPendingRestartTag
                : s.modelInstalledTag);
      rows.add(
        _buildInstalledRow(
          rowKey: Key('installed_model_row_${item.fileName}'),
          benchmarkTriggerKey: isActive
              ? const Key('model_bench_trigger')
              : Key('model_bench_trigger_${item.fileName}'),
          title: item.fileName,
          subtitle: subtitle,
          benchmarkStatus: _benchmarkStatusLabel(bench, s),
          sizeLabel: _formatSize(item.sizeBytes),
          selected: isSelected,
          pal: pal,
          onTap: () => _selectInstalledModel(item.fileName),
          benchmarkActionLabel: s.benchmarkTriggerAction,
          onBenchmarkTap: () => _openBenchmark(
            modelName: item.fileName,
            modelSourceKey: 'private_files',
            initialRecord: bench,
          ),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    return rows;
  }

  Widget _buildInstalledRow({
    Key? rowKey,
    Key? benchmarkTriggerKey,
    required String title,
    required String subtitle,
    String? benchmarkStatus,
    required String sizeLabel,
    required bool selected,
    required MorandiPalette pal,
    required VoidCallback? onTap,
    String? benchmarkActionLabel,
    VoidCallback? onBenchmarkTap,
  }) {
    final content = Padding(
      padding: const EdgeInsets.symmetric(vertical: 15),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Icon(
            selected ? Icons.check_circle_rounded : Icons.inventory_2_outlined,
            size: 19,
            color: selected ? pal.accent : pal.inkSecondary,
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 15.5,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 2),
                Wrap(
                  spacing: 6,
                  runSpacing: 2,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    Text(
                      subtitle,
                      style: TextStyle(
                        color: selected ? pal.accent : pal.inkSecondary,
                        fontSize: 12.5,
                      ),
                    ),
                    if (benchmarkStatus != null) ...[
                      Text(
                        '·',
                        style: TextStyle(
                          color: pal.inkSecondary.withValues(alpha: 0.55),
                          fontSize: 12.5,
                        ),
                      ),
                      Text(
                        benchmarkStatus,
                        style: TextStyle(
                          color: pal.inkSecondary,
                          fontSize: 12.5,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ],
                  ],
                ),
              ],
            ),
          ),
          if (sizeLabel.isNotEmpty) ...[
            const SizedBox(width: 10),
            Text(
              sizeLabel,
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 13,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ],
          if (benchmarkActionLabel != null && onBenchmarkTap != null) ...[
            const SizedBox(width: 8),
            InkWell(
              key: benchmarkTriggerKey,
              borderRadius: BorderRadius.circular(8),
              onTap: onBenchmarkTap,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
                child: Text(
                  '$benchmarkActionLabel ›',
                  style: TextStyle(
                    color: pal.accent,
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
            ),
          ],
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

  Widget _buildCatalogRow(
    ModelCatalogEntry entry,
    AppStrings s,
    MorandiPalette pal,
  ) {
    final isComingSoon = entry.status == ModelCatalogStatus.comingSoon;
    final isSelected = !isComingSoon && _selectedModelId == entry.id;
    final target = _targetForDevice(entry);
    final displayBytes =
        (target != null && target.sizeBytes > 0) ? target.sizeBytes : entry.sizeBytes;
    final sizeText = isComingSoon ? '' : _formatSize(displayBytes);
    final caps = isComingSoon ? '' : _capabilitiesLabel(entry, s);
    final titleColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.48)
        : pal.ink;
    final subColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.42)
        : pal.inkSecondary;

    final rowContent = Padding(
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Flexible(
                      child: Text(
                        _entryName(entry, s),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: titleColor,
                          fontSize: 16,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ),
                    if (sizeText.isNotEmpty) ...[
                      const SizedBox(width: 10),
                      Text(
                        sizeText,
                        key: Key('model_size_${entry.id}'),
                        style: TextStyle(
                          color: subColor,
                          fontSize: 13.5,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 4),
                Text(
                  isComingSoon ? s.modelComingSoon : caps,
                  style: TextStyle(color: subColor, fontSize: 13),
                ),
              ],
            ),
          ),
          const SizedBox(width: 12),
          if (!isComingSoon)
            if (widget.onboarding || _manageShowAcquire)
              _RadioDot(selected: isSelected, accent: pal.accent, ink: pal.ink)
            else
              Text(
                '${s.modelGetAction} ›',
                style: TextStyle(
                  color: pal.accent,
                  fontSize: 13.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
        ],
      ),
    );

    if (isComingSoon) {
      return Semantics(
        key: Key('model_row_${entry.id}'),
        enabled: false,
        child: rowContent,
      );
    }

    return Semantics(
      selected: isSelected,
      button: true,
      child: InkWell(
        key: Key('model_row_${entry.id}'),
        onTap: () {
          HapticFeedback.selectionClick();
          setState(() {
            _selectedModelId = entry.id;
            if (!widget.onboarding) _manageShowAcquire = true;
          });
        },
        child: rowContent,
      ),
    );
  }

  Widget _buildSourceSection(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final options = [
      (_ModelSource.cn, s.modelSourceCn, 'model_source_cn'),
      (_ModelSource.intl, s.modelSourceIntl, 'model_source_intl'),
      (_ModelSource.local, s.modelSourceLocal, 'model_source_local'),
    ];
    final hint = switch (_source) {
      _ModelSource.cn => s.modelSourceCnHint,
      _ModelSource.intl => s.modelSourceIntlHint,
      _ModelSource.local => s.modelSourceLocalHint,
    };

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _buildSectionLabel(s.modelSourceTitle, pal),
        const SizedBox(height: 10),
        DecoratedBox(
          decoration: BoxDecoration(
            border: Border.all(color: hairline, width: 0.9),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            children: [
              for (var i = 0; i < options.length; i++) ...[
                if (i > 0)
                  Container(width: 0.8, height: 34, color: hairline),
                Expanded(
                  child: Semantics(
                    selected: _source == options[i].$1,
                    button: true,
                    child: InkWell(
                      key: Key(options[i].$3),
                      borderRadius: BorderRadius.horizontal(
                        left: i == 0 ? const Radius.circular(9) : Radius.zero,
                        right: i == options.length - 1
                            ? const Radius.circular(9)
                            : Radius.zero,
                      ),
                      onTap: _downloading
                          ? null
                          : () => _selectSource(options[i].$1),
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: _source == options[i].$1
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
                              color: _source == options[i].$1
                                  ? pal.accent
                                  : pal.inkSecondary,
                              fontSize: 13,
                              fontWeight: _source == options[i].$1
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

  Widget _buildFooter(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final ctaLabel = switch (_source) {
      _ModelSource.cn => s.modelCtaCn,
      _ModelSource.intl => s.modelCtaIntl,
      _ModelSource.local => s.modelCtaLocal,
    };

    final showPrimaryCta = widget.onboarding || _manageShowAcquire;

    return Padding(
      padding: const EdgeInsets.fromLTRB(22, 10, 22, 16),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (_downloading) ...[
            Row(
              children: [
                Text(
                  s.modelDownloadingLabel,
                  style: TextStyle(color: pal.inkSecondary, fontSize: 12.5),
                ),
                const Spacer(),
                Text(
                  '${(_downloadProgress * 100).round()}%',
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 12.5,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            ClipRRect(
              borderRadius: BorderRadius.circular(2),
              child: LinearProgressIndicator(
                key: const Key('model_download_progress'),
                value: _downloadProgress > 0 ? _downloadProgress : null,
                minHeight: 3,
                backgroundColor: hairline,
                color: pal.accent,
              ),
            ),
            const SizedBox(height: 10),
            TextButton(
              key: const Key('model_cancel_download_btn'),
              onPressed: _cancelling ? null : _cancelDownload,
              child: Text(
                s.modelCancelDownloadBtn,
                style: TextStyle(color: pal.inkSecondary),
              ),
            ),
          ] else if (showPrimaryCta) ...[
            FilledButton(
              key: const Key('model_primary_cta'),
              onPressed: _importing ? null : _handlePrimaryAction,
              style: FilledButton.styleFrom(
                backgroundColor: pal.accent,
                foregroundColor: pal.surfaceBottom,
                disabledBackgroundColor: pal.accent.withValues(alpha: 0.45),
                minimumSize: const Size(double.infinity, 48),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
              child: Text(
                _importing ? s.modelImportingLabel : ctaLabel,
                style: const TextStyle(
                  fontSize: 14.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ] else ...[
            OutlinedButton(
              key: const Key('model_manage_import_btn'),
              onPressed: _importing ? null : _importFromFolder,
              style: OutlinedButton.styleFrom(
                foregroundColor: pal.ink,
                side: BorderSide(color: hairline, width: 1.0),
                minimumSize: const Size(double.infinity, 48),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
              child: Text(
                _importing ? s.modelImportingLabel : s.modelImportFolderBtn,
                style: const TextStyle(
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                ),
              ),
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

class _RadioDot extends StatelessWidget {
  const _RadioDot({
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
