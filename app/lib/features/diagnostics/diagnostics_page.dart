import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/diagnostic_snapshot.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';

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
  // Retain exactly what was previewed, including across language changes.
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

  // Event-driven read-only refresh: NEVER discards `_runId` or clears self-check WAV.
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
        // Only swap displayed snapshot when no exported self-check clip is pinned.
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
    if (saved == null) return; // Picker cancelled.
    final s = AppStrings.of(context);
    _notify(saved ? s.selfCheckSaved : s.selfCheckSaveFailed);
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
    final palette = widget.palette;
    final background = Color.lerp(sheetBg, palette.surfaceFlat, .5);
    return Scaffold(
      backgroundColor: background,
      appBar: AppBar(
        backgroundColor: background,
        foregroundColor: sheetInk,
        surfaceTintColor: Colors.transparent,
        title: Text(s.diagnostics),
        actions: [
          IconButton(
            key: const Key('diagnostics_refresh'),
            tooltip: s.retry,
            onPressed: _running || _saving ? null : _retrySnapshot,
            icon: const Icon(Icons.refresh_rounded),
          ),
        ],
      ),
      body: SafeArea(
        top: false,
        child: FutureBuilder<DiagnosticSnapshot?>(
          future: _snapshot,
          builder: (context, state) {
            if (state.connectionState != ConnectionState.done) {
              return const Center(child: CircularProgressIndicator());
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
                      style: const TextStyle(color: sheetInk),
                    ),
                    TextButton(
                      onPressed: _running ? null : retry,
                      child: Text(
                        _running ? s.selfCheckRunning : s.retry,
                        style: TextStyle(color: palette.accent),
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
                    padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Row(
                          children: [
                            Icon(
                              Icons.lock_outline_rounded,
                              size: 18,
                              color: palette.accent,
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                s.localOnly,
                                style: TextStyle(
                                  fontWeight: FontWeight.w600,
                                  color: palette.accent,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          s.selfCheckHint,
                          style: const TextStyle(color: sheetInk, height: 1.35),
                        ),
                        const SizedBox(height: 10),
                        OutlinedButton(
                          onPressed: _running || _saving ? null : _run,
                          style: OutlinedButton.styleFrom(
                            foregroundColor: palette.accent,
                            side: BorderSide(color: palette.accent),
                            minimumSize: const Size(0, 48),
                          ),
                          child: Text(
                            _running ? s.selfCheckRunning : s.runSelfCheck,
                          ),
                        ),
                        if (!_running && summary != null)
                          Padding(
                            padding: const EdgeInsets.only(top: 12),
                            child: Semantics(
                              liveRegion: true,
                              child: Text(
                                summary,
                                textAlign: TextAlign.center,
                                style: const TextStyle(
                                  color: sheetInk,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          ),
                        if (_runId != null)
                          TextButton.icon(
                            onPressed: _saving ? null : _save,
                            style: TextButton.styleFrom(
                              foregroundColor: palette.accent,
                            ),
                            icon: const Icon(Icons.save_alt_rounded, size: 18),
                            label: Text(s.exportSelfCheck),
                          ),
                        const SizedBox(height: 14),
                        Text(
                          s.diagnosticsPrivacy,
                          style: const TextStyle(color: sheetInk, height: 1.45),
                        ),
                        const SizedBox(height: 12),
                        Container(
                          padding: const EdgeInsets.all(14),
                          decoration: BoxDecoration(
                            color: sheetBg.withValues(alpha: .6),
                            borderRadius: BorderRadius.circular(16),
                          ),
                          child: Text(
                            report,
                            style: const TextStyle(
                              fontFamily: 'monospace',
                              color: sheetInk,
                              fontSize: 12.5,
                              height: 1.55,
                            ),
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          s.diagnosticsClipboard,
                          style: const TextStyle(
                            color: sheetMuted,
                            fontSize: 13,
                            height: 1.45,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                Divider(height: 1, color: sheetInk.withValues(alpha: .08)),
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
                  child: FilledButton.icon(
                    onPressed: _running ? null : () => _copy(report),
                    style: FilledButton.styleFrom(
                      backgroundColor: palette.accent,
                      foregroundColor: sheetBg,
                      minimumSize: const Size(0, 48),
                    ),
                    icon: const Icon(Icons.copy_rounded, size: 18),
                    label: Text(s.copyReport),
                  ),
                ),
                TextButton.icon(
                  onPressed: _openIssue,
                  style: TextButton.styleFrom(foregroundColor: sheetMuted),
                  icon: const Icon(Icons.open_in_new_rounded, size: 16),
                  label: Text(s.openIssue),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
