import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/diagnostic_snapshot.dart';
import '../../core/platform/tts_platform_channel.dart';

/// Unified cardless hardware diagnostics page (`06 硬件诊断`).
/// Adapts seamlessly to dark anodized-aluminum and light Braun-ceramic shells.
class DiagnosticsPage extends StatefulWidget {
  const DiagnosticsPage({
    super.key,
    required this.bridge,
    required this.palette,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;

  @override
  State<DiagnosticsPage> createState() => _DiagnosticsPageState();
}

class _DiagnosticsPageState extends State<DiagnosticsPage>
    with WidgetsBindingObserver {
  late Future<DiagnosticSnapshot?> _snapshot = _loadSnapshot(silent: false);

  StreamSubscription<EngineInitProgress>? _initSub;
  Timer? _fallbackTimer;
  int _fallbackTicks = 0;
  static const int _maxFallbackTicks = 6;
  int _refreshSeq = 0;
  bool _appVisible = true;
  DiagnosticInitState _lastInitState = DiagnosticInitState.unknown;

  String? _runId;
  bool _running = false;
  bool _runUnavailable = false;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initSub = widget.bridge.engineInitEvents.listen(
      (progress) {
        if (!mounted || !_appVisible || _running || _saving) return;
        if (progress.stage == EngineInitStage.ready ||
            progress.stage == EngineInitStage.missing ||
            progress.stage == EngineInitStage.failed ||
            progress.stage == EngineInitStage.deferred ||
            progress.stage == EngineInitStage.traceUpdated) {
          _silentRefresh();
        }
      },
      onError: (_) {},
    );
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    _appVisible = state == AppLifecycleState.resumed;
    if (!_appVisible) {
      _cancelFallbackTimer();
    } else if (_lastInitState == DiagnosticInitState.loading &&
        !_running &&
        !_saving) {
      _scheduleFallbackIfNeeded();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _initSub?.cancel();
    _cancelFallbackTimer();
    final id = _runId;
    if (id != null) unawaited(widget.bridge.discardSelfCheck(id));
    super.dispose();
  }

  void _cancelFallbackTimer() {
    _fallbackTimer?.cancel();
    _fallbackTimer = null;
  }

  void _scheduleFallbackIfNeeded() {
    if (!_appVisible || _running || _saving) return;
    if (_lastInitState != DiagnosticInitState.loading) {
      _cancelFallbackTimer();
      return;
    }
    if (_fallbackTimer != null || _fallbackTicks >= _maxFallbackTicks) return;
    _fallbackTimer = Timer(const Duration(seconds: 3), () {
      _fallbackTimer = null;
      if (!mounted || !_appVisible || _running || _saving) return;
      _fallbackTicks += 1;
      _silentRefresh();
    });
  }

  Future<DiagnosticSnapshot?> _loadSnapshot({required bool silent}) async {
    final seq = ++_refreshSeq;
    final snap = await widget.bridge.getDiagnosticSnapshot();
    if (!mounted || seq != _refreshSeq) return null;
    if (snap != null) {
      _lastInitState = snap.initState;
      if (snap.initState == DiagnosticInitState.loading) {
        _scheduleFallbackIfNeeded();
      } else {
        _cancelFallbackTimer();
      }
    }
    return snap;
  }

  void _silentRefresh() {
    if (_running || _saving || !_appVisible) return;
    final seq = ++_refreshSeq;
    unawaited(
      widget.bridge.getDiagnosticSnapshot().then((snap) {
        if (!mounted || seq != _refreshSeq || _running || _saving) return;
        if (snap == null) return;
        _lastInitState = snap.initState;
        if (snap.initState == DiagnosticInitState.loading) {
          _scheduleFallbackIfNeeded();
        } else {
          _cancelFallbackTimer();
        }
        if (_runId == null) {
          setState(() {
            _snapshot = Future.value(snap);
          });
        }
      }, onError: (_) {}),
    );
  }

  void _retrySnapshot() {
    if (_running || _saving) return;
    _cancelFallbackTimer();
    _fallbackTicks = 0;
    final id = _runId;
    if (id != null) unawaited(widget.bridge.discardSelfCheck(id));
    setState(() {
      _runId = null;
      _runUnavailable = false;
      _snapshot = _loadSnapshot(silent: false);
    });
  }

  Future<void> _run() async {
    if (_running || _saving) return;
    _cancelFallbackTimer();
    _refreshSeq += 1;
    final bridge = widget.bridge;
    setState(() {
      _runId = null;
      _running = true;
    });
    SelfCheckResult? result;
    try {
      result = await bridge.runSelfCheck();
    } on Exception {
      // Keep native error details out of diagnostics and UI.
    }
    final id = result?.exportId;
    if (!mounted) {
      if (id != null) await bridge.discardSelfCheck(id);
      return;
    }
    setState(() {
      _running = false;
      _runId = id;
      _runUnavailable = result == null;
      _snapshot = Future.value(result?.snapshot);
    });
  }

  Future<void> _save() async {
    final id = _runId;
    if (id == null || _running || _saving) return;
    setState(() => _saving = true);
    bool? saved;
    try {
      saved = await widget.bridge.exportSelfCheck(id);
    } on Exception {
      saved = false;
    }
    if (!mounted) return;
    setState(() => _saving = false);
    _scheduleFallbackIfNeeded();
    if (saved == null) return;
    final s = AppStrings.of(context);
    _notify(saved ? s.selfCheckSaved : s.selfCheckSaveFailed);
  }

  Future<void> _saveReport(String report) async {
    if (_running || _saving) return;
    setState(() => _saving = true);
    bool? saved;
    try {
      saved = await widget.bridge.exportDiagnosticsReport(report);
    } on Exception {
      saved = false;
    }
    if (!mounted) return;
    setState(() => _saving = false);
    _scheduleFallbackIfNeeded();
    if (saved == null) return;
    final s = AppStrings.of(context);
    _notify(saved ? s.reportSaved : s.reportSaveFailed);
  }

  Future<void> _copy(String report) async {
    try {
      await Clipboard.setData(ClipboardData(text: report));
      if (mounted) _notify(AppStrings.of(context).reportCopied);
    } on Exception {
      if (mounted) _notify(AppStrings.of(context).copyFailed);
    }
  }

  Future<void> _openIssue() async {
    final opened = await widget.bridge.openExternalUrl(
      'https://github.com/keanji-x/bellbird/issues/new',
    );
    if (!opened && mounted) _notify(AppStrings.of(context).issueFailed);
  }

  void _notify(String text) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(text)));
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final overlayBrightness = pal.isLight ? Brightness.dark : Brightness.light;

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: overlayBrightness,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: overlayBrightness,
      ),
      child: Scaffold(
        backgroundColor: pal.surfaceBottom,
        appBar: AppBar(
          backgroundColor: pal.surfaceTop,
          foregroundColor: pal.ink,
          surfaceTintColor: Colors.transparent,
          elevation: 0,
          title: Text(
            s.diagnostics,
            style: TextStyle(
              color: pal.ink,
              fontSize: 17,
              fontWeight: FontWeight.w600,
            ),
          ),
          actions: [
            IconButton(
              key: const Key('diagnostics_refresh'),
              tooltip: s.retry,
              onPressed: _running || _saving ? null : _retrySnapshot,
              icon: Icon(Icons.refresh_rounded, color: pal.iconMuted),
            ),
          ],
        ),
        body: DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: const Alignment(-0.3, -1),
              end: const Alignment(0.1, 1),
              colors: [pal.surfaceTop, pal.surfaceBottom],
            ),
          ),
          child: SafeArea(
            top: false,
            child: FutureBuilder<DiagnosticSnapshot?>(
              future: _snapshot,
              builder: (context, state) {
                if (state.connectionState != ConnectionState.done) {
                  return Center(
                    child: CircularProgressIndicator(color: pal.accent),
                  );
                }
                final snapshot = state.data;
                if (snapshot == null) {
                  final retry = _runUnavailable ? _run : _retrySnapshot;
                  return Center(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          _runUnavailable ? s.selfCheckFailed : s.reportFailed,
                          style: TextStyle(color: pal.ink),
                        ),
                        const SizedBox(height: 8),
                        TextButton(
                          onPressed: _running ? null : retry,
                          child: Text(
                            _running ? s.selfCheckRunning : s.retry,
                            style: TextStyle(color: pal.iconMuted),
                          ),
                        ),
                      ],
                    ),
                  );
                }
                final report = snapshot.report;
                final summary = switch (snapshot.verdict) {
                  final verdict? => s.selfCheckSummary(verdict),
                  null => null,
                };
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Expanded(
                      child: SingleChildScrollView(
                        padding: const EdgeInsets.fromLTRB(22, 8, 22, 20),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            BraunEtchedRow(
                              palette: pal,
                              showTopBorder: true,
                              leading: Icon(
                                Icons.lock_outline_rounded,
                                size: 17,
                                color: pal.accent,
                              ),
                              title: s.localOnly,
                              subtitle: s.selfCheckHint,
                            ),
                            if (!_running && summary != null)
                              Semantics(
                                liveRegion: true,
                                child: BraunEtchedRow(
                                  palette: pal,
                                  title: summary,
                                  isActiveState: true,
                                ),
                              ),
                            if (_runId != null)
                              BraunEtchedRow(
                                palette: pal,
                                leading: Icon(
                                  Icons.save_alt_rounded,
                                  size: 17,
                                  color: pal.iconMuted,
                                ),
                                title: s.exportSelfCheck,
                                showChevron: true,
                                onTap: _saving ? null : _save,
                              ),
                            BraunEtchedRow(
                              palette: pal,
                              leading: Icon(
                                Icons.description_outlined,
                                size: 17,
                                color: pal.iconMuted,
                              ),
                              title: s.exportReport,
                              showChevron: true,
                              onTap: (_running || _saving)
                                  ? null
                                  : () => _saveReport(report),
                            ),
                            const SizedBox(height: 12),
                            Text(
                              s.diagnosticsPrivacy,
                              style: TextStyle(
                                color: pal.iconMuted,
                                fontSize: 13,
                                height: 1.48,
                              ),
                            ),
                            const SizedBox(height: 6),
                            BraunEtchedField(
                              palette: pal,
                              readOnly: true,
                              monospace: true,
                              readOnlyText: report,
                              maxLines: null,
                            ),
                            const SizedBox(height: 10),
                            Text(
                              s.diagnosticsClipboard,
                              style: TextStyle(
                                color: pal.iconMuted,
                                fontSize: 12.5,
                                height: 1.45,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    Container(
                      padding: const EdgeInsets.fromLTRB(22, 12, 22, 10),
                      decoration: BoxDecoration(
                        border: Border(
                          top: BorderSide(color: pal.hairline, width: 0.8),
                        ),
                      ),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          BraunPrimaryButton(
                            palette: pal,
                            label: s.copyReport,
                            enabled: !_running,
                            onPressed: _running ? null : () => _copy(report),
                          ),
                          const SizedBox(height: 6),
                          Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Flexible(
                                child: TextButton(
                                  onPressed: _running || _saving ? null : _run,
                                  style: TextButton.styleFrom(
                                    foregroundColor: pal.iconMuted,
                                  ),
                                  child: Text(
                                    _running
                                        ? s.selfCheckRunning
                                        : s.runSelfCheck,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              ),
                              Container(
                                width: 0.8,
                                height: 14,
                                color: pal.hairline,
                              ),
                              Flexible(
                                child: TextButton(
                                  onPressed: _openIssue,
                                  style: TextButton.styleFrom(
                                    foregroundColor: pal.iconMuted,
                                  ),
                                  child: Text(
                                    s.openIssue,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ],
                );
              },
            ),
          ),
        ),
      ),
    );
  }
}
