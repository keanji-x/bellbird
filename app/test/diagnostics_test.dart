import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/diagnostic_snapshot.dart';
import 'package:bellbird/features/diagnostics/diagnostics_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/shell/braun_voice_home.dart';

import 'fake_voice_platform_bridge.dart';

void main() {
  test('verdict is typed and never inferred from the report', () {
    const text = 'protocol=1 outcome=DONE verdict=HEALTHY';
    for (final code in [null, 'UNKNOWN', 'private text', 1]) {
      final data = DiagnosticSnapshot.fromMap({
        'report': text,
        'verdict': code,
      });
      expect(data?.report, text);
      expect(data?.verdict, isNull);
    }
    for (final verdict in SelfCheckVerdict.values) {
      final data = DiagnosticSnapshot.fromMap({
        'report': text,
        'verdict': verdict.code,
      });
      expect(data?.verdict, verdict);
    }
    expect(DiagnosticSnapshot.fromMap({'report': 123}), isNull);
    expect(DiagnosticSnapshot.fromMap({'report': ''}), isNull);

    final structured = DiagnosticSnapshot.fromMap({
      'report': 'opaque',
      'initState': 'DEFERRED',
      'traceState': 'AVAILABLE',
    });
    expect(structured?.initState, DiagnosticInitState.deferred);
    expect(structured?.traceState, NativeTraceState.available);
    expect(
      DiagnosticSnapshot.fromMap({'report': 'opaque', 'initState': 'NOPE'})
          ?.initState,
      DiagnosticInitState.unknown,
    );
  });

  testWidgets(
    'leaving during synthesis discards a late clip without exporting',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      final pending = Completer<Map<String, String>>();
      final discarded = <Object?>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'getDiagnosticSnapshot':
            return {'report': 'stats'};
          case 'runSelfCheck':
            return pending.future;
          case 'discardSelfCheck':
            discarded.add(call.arguments);
            return null;
          default:
            fail('Unexpected method: ${call.method}');
        }
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: DiagnosticsPage(
              bridge: AndroidVoicePlatformBridge(),
              palette: MorandiPalette.slateMist,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text('运行 5 秒标准自检'));
      await tester.pumpWidget(const SizedBox());
      pending.complete({'report': 'stats', 'exportId': '19'});
      await tester.pumpAndSettle();
      expect(discarded, ['19']);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('only a fresh public check can launch the WAV picker', (
    tester,
  ) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    const sensitive = 'private preview /data/voice.wav';
    final messenger = tester.binding.defaultBinaryMessenger;
    final first = Completer<Map<String, String>>();
    final calls = <String>[];
    var runs = 0;
    messenger.setMockMethodCallHandler(channel, (call) async {
      calls.add(call.method);
      switch (call.method) {
        case 'getDiagnosticSnapshot':
          expect(call.arguments, isNull);
          return {'report': 'stats 0', 'exportId': 'invalid'};
        case 'runSelfCheck':
          expect(call.arguments, isNull);
          if (++runs == 1) return first.future;
          if (runs == 2) return null;
          if (runs == 3) {
            return {'report': 'stats 3', 'verdict': 'SUBGRAPH_ANOMALY'};
          }
          throw PlatformException(code: 'error', message: sensitive);
        case 'exportSelfCheck':
          expect(call.arguments, '17');
          return null; // cancelled
        default:
          fail('Unexpected method: ${call.method}');
      }
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    await tester.pumpWidget(
      MaterialApp(
        home: AppLanguageScope(
          controller: AppLanguageController(AppLanguage.en),
          child: DiagnosticsPage(
            bridge: AndroidVoicePlatformBridge(),
            palette: MorandiPalette.slateMist,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final run = find.text('Run 5s Self-Check');
    final save = find.text('Save test WAV');
    expect(calls, ['getDiagnosticSnapshot']);
    expect(save, findsNothing);
    await tester.tap(run);
    await tester.tap(run);
    await tester.pump();
    expect(runs, 1);
    expect(find.text('Running…'), findsOneWidget);
    expect(save, findsNothing);
    first.complete({
      'report': 'different format',
      'verdict': 'HEALTHY',
      'exportId': '17',
    });
    await tester.pumpAndSettle();
    expect(find.text('Self-check passed'), findsOneWidget);
    expect(save, findsOneWidget);
    expect(calls, ['getDiagnosticSnapshot', 'runSelfCheck']);
    await tester.tap(save);
    await tester.pumpAndSettle();
    expect(calls.last, 'exportSelfCheck');
    expect(find.text('Test WAV saved'), findsNothing);
    await tester.tap(run);
    await tester.pumpAndSettle();
    expect(find.text('Check incomplete. Try again later.'), findsOneWidget);
    expect(find.text('Self-check passed'), findsNothing);
    expect(find.text('different format'), findsNothing);
    expect(find.text('Copy report'), findsNothing);
    expect(save, findsNothing);
    await tester.tap(find.text('Retry'));
    await tester.pumpAndSettle();
    expect(find.text('stats 3'), findsOneWidget);
    expect(find.text('Model computation anomaly'), findsOneWidget);
    expect(find.text('Check incomplete. Try again later.'), findsNothing);
    expect(find.byType(SnackBar), findsNothing);
    expect(save, findsNothing);
    await tester.tap(run);
    await tester.pumpAndSettle();
    expect(find.text('Check incomplete. Try again later.'), findsOneWidget);
    expect(find.text('Model computation anomaly'), findsNothing);
    expect(find.text('Copy report'), findsNothing);
    expect(save, findsNothing);
    expect(find.textContaining(sensitive), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    '320dp preview and explicit copy share one immutable bilingual snapshot',
    (tester) async {
      tester.view.physicalSize = const Size(320, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final bridge = FakeVoicePlatformBridge()
        ..verdict = SelfCheckVerdict.pcmAnomaly
        ..report =
            '## Bellbird diagnostics v2\n```text\n${'peak_abs=16384\n' * 60}```';
      final original = bridge.report!;
      final language = AppLanguageController(AppLanguage.en);
      final clipboard = <String>[];
      final messenger = tester.binding.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
        if (call.method == 'Clipboard.setData') {
          clipboard.add(call.arguments['text'] as String);
        }
        return null;
      });
      addTearDown(
        () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
      );
      await tester.pumpWidget(
        MaterialApp(
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: const TextScaler.linear(1.35)),
            child: AppLanguageScope(controller: language, child: child!),
          ),
          home: DiagnosticsPage(
            bridge: bridge,
            palette: MorandiPalette.slateMist,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text(original), findsOneWidget);
      expect(find.text('Audio output anomaly'), findsOneWidget);
      expect(find.text('Copy report'), findsOneWidget);
      expect(tester.takeException(), isNull);
      expect(clipboard, isEmpty);
      expect(bridge.openedExternalUrls, isEmpty);

      bridge.report = 'changed after preview';
      language.setPreference(AppLanguage.es);
      await tester.pumpAndSettle();
      expect(find.text('Diagnóstico'), findsOneWidget);
      expect(find.text('Anomalía en la salida de audio'), findsOneWidget);
      expect(find.text('Copiar informe'), findsOneWidget);
      expect(find.text(original), findsOneWidget);
      expect(tester.takeException(), isNull);

      language.setPreference(AppLanguage.zh);
      await tester.pumpAndSettle();
      expect(find.text('诊断报告'), findsOneWidget);
      expect(find.text('输出音频异常'), findsOneWidget);
      expect(find.text(original), findsOneWidget);
      await tester.drag(
        find.byType(SingleChildScrollView),
        const Offset(0, -2400),
      );
      await tester.pumpAndSettle();
      expect(
        tester.getBottomLeft(find.text(original)).dy,
        lessThanOrEqualTo(tester.getTopLeft(find.text('复制报告')).dy),
      );
      await tester.tap(find.text('打开 GitHub 议题页'));
      await tester.pumpAndSettle();
      expect(clipboard, isEmpty);
      expect(bridge.openedExternalUrls, [
        'https://github.com/keanji-x/bellbird/issues/new',
      ]);
      await tester.tap(find.text('复制报告'));
      await tester.pumpAndSettle();
      expect(clipboard, [original]);
      expect(bridge.diagnosticCalls, 1);
      expect(bridge.openedExternalUrls, hasLength(1));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'platform failures never render exception details and retry is explicit',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      const sensitive = '我的书名 /data/private/custom_voice.wav';
      final messenger = tester.binding.defaultBinaryMessenger;
      var calls = 0;
      messenger.setMockMethodCallHandler(channel, (call) async {
        expect(call.method, 'getDiagnosticSnapshot');
        expect(call.arguments, isNull);
        calls++;
        if (calls == 1) {
          throw PlatformException(code: 'error', message: sensitive);
        }
        return {'report': '## Bellbird diagnostics v2'};
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: DiagnosticsPage(
              bridge: AndroidVoicePlatformBridge(),
              palette: MorandiPalette.dustyRose,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining(sensitive), findsNothing);
      expect(find.text('Copy report'), findsNothing);
      expect(find.text('Open GitHub Issues'), findsNothing);
      expect(calls, 1);
      await tester.tap(find.text('Retry'));
      await tester.pumpAndSettle();
      expect(find.text('Copy report'), findsOneWidget);
      expect(calls, 2);
    },
  );

  testWidgets(
    'refresh button reloads snapshot, clears stale self-check export, and disables while running',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      final pendingCheck = Completer<Map<String, String>>();
      final discarded = <Object?>[];
      var snapshotCalls = 0;
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'getDiagnosticSnapshot':
            snapshotCalls++;
            return {
              'report': snapshotCalls == 1 ? 'init=LOADING' : 'init=READY',
            };
          case 'runSelfCheck':
            return pendingCheck.future;
          case 'discardSelfCheck':
            discarded.add(call.arguments);
            return null;
          default:
            fail('Unexpected method: ${call.method}');
        }
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: DiagnosticsPage(
              bridge: AndroidVoicePlatformBridge(),
              palette: MorandiPalette.slateMist,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('init=LOADING'), findsOneWidget);
      final refresh = find.byKey(const Key('diagnostics_refresh'));
      expect(refresh, findsOneWidget);
      await tester.tap(refresh);
      await tester.pumpAndSettle();
      expect(snapshotCalls, 2);
      expect(find.text('init=READY'), findsOneWidget);

      await tester.tap(find.text('Run 5s Self-Check'));
      await tester.pump();
      expect(tester.widget<IconButton>(refresh).onPressed, isNull);
      pendingCheck.complete({
        'report': 'self check report',
        'verdict': 'HEALTHY',
        'exportId': '42',
      });
      await tester.pumpAndSettle();
      expect(find.text('Save test WAV'), findsOneWidget);
      await tester.tap(refresh);
      await tester.pumpAndSettle();
      expect(snapshotCalls, 3);
      expect(discarded, ['42']);
      expect(find.text('Save test WAV'), findsNothing);
      expect(find.text('init=READY'), findsOneWidget);
    },
  );

  testWidgets(
    'crash-loop deferral skips ModelSelectionPage mount and deduplicates Retry taps',
    (tester) async {
      final retryCompleter = Completer<EngineStatus>();
      final bridge = _CrashLoopSpyBridge(retryCompleter);
      final language = AppLanguageController(AppLanguage.en);
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: language,
            child: BraunVoiceHome(
              bridge: bridge,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Banner visible, ModelSelectionPage NOT mounted, no local model verification/guide calls.
      expect(find.byKey(const Key('crash_loop_recovery_banner')), findsOneWidget);
      expect(find.byType(ModelSelectionPage), findsNothing);
      expect(bridge.listLocalCalls, 0);
      expect(bridge.guideCalls, 0);

      // Rapid Retry taps must only fire once while retry is in flight.
      final retryBtn = find.byKey(const Key('crash_loop_retry_init'));
      await tester.tap(retryBtn);
      await tester.pump();
      expect(tester.widget<OutlinedButton>(retryBtn).onPressed, isNull);
      await tester.tap(retryBtn, warnIfMissed: false);
      await tester.pump();
      expect(bridge.retryAfterCrashLoopCalls, 1);

      // Completing retry still deferred re-enables button without mounting ModelSelectionPage.
      retryCompleter.complete(
        const EngineStatus(
          ready: false,
          initState: 'DEFERRED',
          recovery: 'CRASH_LOOP',
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.widget<OutlinedButton>(retryBtn).onPressed, isNotNull);
      expect(find.byType(ModelSelectionPage), findsNothing);
      expect(bridge.listLocalCalls, 0);

      // Explicitly opening Models mounts ModelSelectionPage on demand.
      await tester.tap(find.byKey(const Key('crash_loop_open_models')));
      await tester.pumpAndSettle();
      expect(find.byType(ModelSelectionPage), findsOneWidget);
      expect(bridge.listLocalCalls, greaterThan(0));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'diagnosticsPrivacy renders completely without truncation at 320dp @ 1.35x',
    (tester) async {
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.reset);

      final bridge = FakeVoicePlatformBridge();
      final lang = AppLanguageController(AppLanguage.zh);
      await tester.pumpWidget(
        AppLanguageScope(
          controller: lang,
          child: MaterialApp(
            locale: const Locale('zh', 'CN'),
            localizationsDelegates: AppStrings.localizationsDelegates,
            supportedLocales: AppStrings.supportedLocales,
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(context).copyWith(
                size: const Size(320, 640),
                textScaler: const TextScaler.linear(1.35),
              ),
              child: child ?? const SizedBox.shrink(),
            ),
            home: DiagnosticsPage(
              bridge: bridge,
              palette: MorandiPalette.oatKhaki,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final privacyText = tester.widget<Text>(
        find.text(AppStrings.zh.diagnosticsPrivacy),
      );
      expect(privacyText.maxLines, isNull);
      expect(privacyText.overflow, isNot(TextOverflow.ellipsis));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('exportReport sends full report, handles states, and guards re-entry', (tester) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    const report = '## Bellbird diagnostics v2\nverdict=HEALTHY';
    final messenger = tester.binding.defaultBinaryMessenger;
    final exports = <Completer<bool?>>[];
    final checkPending = Completer<Map<String, String>?>();
    final exportedPayloads = <Object?>[];
    messenger.setMockMethodCallHandler(channel, (call) async {
      switch (call.method) {
        case 'getDiagnosticSnapshot': return {'report': report};
        case 'exportDiagnosticsReport':
          exportedPayloads.add(call.arguments);
          final c = Completer<bool?>();
          exports.add(c);
          return c.future;
        case 'runSelfCheck': return checkPending.future;
        default: fail('Unexpected method: ${call.method}');
      }
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    await tester.pumpWidget(MaterialApp(
      home: AppLanguageScope(
        controller: AppLanguageController(AppLanguage.en),
        child: DiagnosticsPage(bridge: AndroidVoicePlatformBridge(), palette: MorandiPalette.slateMist),
      ),
    ));
    await tester.pumpAndSettle();
    final row = find.text('Save report .txt');
    await tester.tap(row);
    await tester.tap(row);
    await tester.pump();
    expect(exportedPayloads, [report]);
    exports.last.complete(null);
    await tester.pumpAndSettle();
    expect(find.byType(SnackBar), findsNothing);
    await tester.tap(row);
    await tester.pump();
    exports.last.complete(true);
    await tester.pumpAndSettle();
    expect(find.text('Report saved'), findsOneWidget);
    await tester.tap(row);
    await tester.pump();
    exports.last.complete(false);
    await tester.pumpAndSettle();
    expect(find.text('Could not save report'), findsOneWidget);
    ScaffoldMessenger.of(tester.element(row)).hideCurrentSnackBar();
    await tester.pumpAndSettle();
    await tester.tap(find.text('Run 5s Self-Check'));
    await tester.pump();
    expect(find.text('Running…'), findsOneWidget);
    await tester.tap(row);
    await tester.pump();
    expect(exportedPayloads, hasLength(3));
    checkPending.complete(null);
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('saving report resumes LOADING fallback polling after pause/resume', (tester) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    final messenger = tester.binding.defaultBinaryMessenger;
    final exports = <Completer<bool?>>[];
    var snapshotCalls = 0;
    messenger.setMockMethodCallHandler(channel, (call) async {
      switch (call.method) {
        case 'getDiagnosticSnapshot':
          snapshotCalls++;
          final ready = snapshotCalls >= 3;
          return {'report': ready ? 'init=READY' : 'init=LOADING', 'initState': ready ? 'READY' : 'LOADING'};
        case 'exportDiagnosticsReport':
          final c = Completer<bool?>();
          exports.add(c);
          return c.future;
        default:
          fail('Unexpected method: ${call.method}');
      }
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    await tester.pumpWidget(MaterialApp(
      home: AppLanguageScope(
        controller: AppLanguageController(AppLanguage.en),
        child: DiagnosticsPage(bridge: AndroidVoicePlatformBridge(), palette: MorandiPalette.slateMist),
      ),
    ));
    await tester.pumpAndSettle();
    final row = find.text('Save report .txt');
    expect(snapshotCalls, 1);

    // Case 1: completed with true after pause/resume.
    await tester.tap(row);
    await tester.pump();
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    exports.last.complete(true);
    await tester.pump();
    await tester.pump(const Duration(seconds: 3));
    await tester.pump();
    expect(snapshotCalls, 2);
    expect(find.text('Report saved'), findsOneWidget);
    ScaffoldMessenger.of(tester.element(row)).hideCurrentSnackBar();
    await tester.pumpAndSettle();

    // Case 2: cancelled (null) after pause/resume still resumes polling.
    await tester.tap(row);
    await tester.pump();
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    exports.last.complete(null);
    await tester.pump();
    expect(find.byType(SnackBar), findsNothing);
    await tester.pump(const Duration(seconds: 3));
    await tester.pumpAndSettle();
    expect(snapshotCalls, 3);
    expect(find.text('init=READY'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}

class _CrashLoopSpyBridge extends FakeVoicePlatformBridge {
  _CrashLoopSpyBridge(this._retryCompleter) {
    engineStatus = const EngineStatus(
      ready: false,
      initState: 'DEFERRED',
      recovery: 'CRASH_LOOP',
    );
  }

  final Completer<EngineStatus> _retryCompleter;
  int listLocalCalls = 0;
  int guideCalls = 0;

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    listLocalCalls++;
    return super.listInstalledLocalModels();
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async {
    guideCalls++;
    return super.getDeviceModelGuideInfo();
  }

  @override
  Future<EngineStatus> retryAfterCrashLoop() {
    retryAfterCrashLoopCalls++;
    return _retryCompleter.future;
  }
}
