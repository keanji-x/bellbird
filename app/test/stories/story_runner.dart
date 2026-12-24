import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/main.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

class StoryViewport {
  const StoryViewport(this.name, this.width, this.height, {this.scale = 1.0});

  final String name;
  final double width;
  final double height;
  final double scale;
  static const double dpr = 2.0;

  Size get physicalSize => Size(width * dpr, height * dpr);

  static const standard = StoryViewport('standard', 392, 872);
  static const narrow = StoryViewport('narrow_320dp', 320, 640, scale: 1.35);
}

class StoryRunner {
  StoryRunner({required this.tester, required this.storyId});

  final WidgetTester tester;
  final String storyId;

  static final bool shotsEnabled =
      Platform.environment['BELLBIRD_STORY_SHOTS'] == '1';
  static final String _outDir = () {
    final env = Platform.environment['BELLBIRD_STORY_OUT_DIR']?.trim();
    return (env != null && env.isNotEmpty) ? env : 'build/stories';
  }();
  static bool _fontsLoaded = false;
  static final List<Map<String, String>> _records = [];

  final GlobalKey _boundaryKey = GlobalKey();
  final List<String> _flutterErrors = [];
  bool _guardsInstalled = false;
  StoryViewport _viewport = StoryViewport.standard;
  Locale _locale = const Locale('zh', 'CN');
  int _stepIndex = 0;

  static Future<void> ensureFonts() async {
    if (_fontsLoaded) return;
    _fontsLoaded = true;
    await _loadFont('Noto Sans CJK SC', const [
      '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
      '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    ]);
    await _loadFont('monospace', const [
      '/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf',
    ]);
    try {
      final loader = FontLoader('MaterialIcons')
        ..addFont(rootBundle.load('fonts/MaterialIcons-Regular.otf'));
      await loader.load();
    } catch (_) {}
  }

  static Future<void> _loadFont(String family, List<String> paths) async {
    final files = paths.map(File.new).where((f) => f.existsSync()).toList();
    if (files.isEmpty) return;
    try {
      final loader = FontLoader(family);
      for (final file in files) {
        loader.addFont(
          Future.value(ByteData.sublistView(file.readAsBytesSync())),
        );
      }
      await loader.load();
    } catch (_) {}
  }

  void _installGuards() {
    if (_guardsInstalled) return;
    _guardsInstalled = true;
    final prev = FlutterError.onError;
    FlutterError.onError = (details) {
      final msg = details.exceptionAsString();
      if (msg.contains('overflowed') || details.library == 'rendering library') {
        _flutterErrors.add(msg);
      }
      prev?.call(details);
    };
    final d = tester.platformDispatcher;
    addTearDown(() {
      FlutterError.onError = prev;
      d.clearLocalesTestValue();
      d.clearLocaleTestValue();
      d.clearTextScaleFactorTestValue();
      tester.view.reset();
    });
  }

  Future<void> mount({
    required VoicePlatformBridge bridge,
    RoleApi? roleApi,
    Locale locale = const Locale('zh', 'CN'),
    StoryViewport viewport = StoryViewport.standard,
    Key? appKey,
  }) async {
    await ensureFonts();
    _installGuards();
    _locale = locale;
    _viewport = viewport;

    final d = tester.platformDispatcher;
    d.localesTestValue = [locale];
    d.localeTestValue = locale;
    d.textScaleFactorTestValue = viewport.scale;
    tester.view.physicalSize = viewport.physicalSize;
    tester.view.devicePixelRatio = StoryViewport.dpr;

    await tester.pumpWidget(
      RepaintBoundary(
        key: _boundaryKey,
        child: BellbirdApp(key: appKey, bridge: bridge, roleApi: roleApi),
      ),
    );
    await tester.pumpAndSettle();
    _assertClean('mount');
  }

  Future<void> step(
    String slug,
    Future<void> Function() action, {
    bool settle = true,
    Duration? pumpDuration,
  }) async {
    _stepIndex++;
    await action();
    if (pumpDuration != null) {
      await tester.pump(pumpDuration);
    } else if (settle) {
      await tester.pumpAndSettle();
    } else {
      await tester.pump();
    }
    _assertClean(slug);
    if (shotsEnabled) await _capture(slug);
  }

  void _assertClean(String label) {
    expect(tester.takeException(), isNull, reason: '[$storyId/$label] exception');
    expect(_flutterErrors, isEmpty, reason: '[$storyId/$label] FlutterError');
  }

  Future<void> _capture(String slug) async {
    final boundary = _boundaryKey.currentContext?.findRenderObject()
        as RenderRepaintBoundary?;
    if (boundary == null) return;
    final image = await tester.runAsync(
      () => boundary.toImage(pixelRatio: StoryViewport.dpr),
    );
    if (image == null) return;
    final data = await tester.runAsync(
      () => image.toByteData(format: ui.ImageByteFormat.png),
    );
    image.dispose();
    if (data == null) return;
    final rel = '$storyId/${_stepIndex.toString().padLeft(2, '0')}_$slug.png';
    final file = File('$_outDir/$rel')..parent.createSync(recursive: true);
    file.writeAsBytesSync(data.buffer.asUint8List());
    _records.add({
      'storyId': storyId,
      'step': slug,
      'viewport': _viewport.name,
      'locale': _locale.toLanguageTag(),
      'png': rel,
    });
  }

  static void flushManifest() {
    if (!shotsEnabled || _records.isEmpty) return;
    final dir = Directory(_outDir)..createSync(recursive: true);
    File('${dir.path}/index.json').writeAsStringSync(
      const JsonEncoder.withIndent('  ').convert({'stories': _records}),
    );
    String esc(String s) => const HtmlEscape().convert(s);
    final cards = _records.map(
      (r) =>
          '<figure><img src="${esc(r['png']!)}" alt="${esc(r['step']!)}">'
          '<figcaption><b>${esc(r['storyId']!)}</b> · ${esc(r['step']!)}'
          '<span>${esc(r['locale']!)} · ${esc(r['viewport']!)}</span></figcaption></figure>',
    );
    File('${dir.path}/storyboard.html').writeAsStringSync('''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Bellbird Storyboard</title>
<style>
body{margin:0;padding:24px;background:#121518;color:#e8edf2;font:13px/1.4 system-ui,sans-serif}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}
figure{margin:0;background:#1c2126;border:1px solid #2b3239;border-radius:10px;overflow:hidden}
img{display:block;width:100%;height:auto}figcaption{padding:8px 10px;display:flex;flex-direction:column}
span{color:#94a3b0;font-size:11px}
</style>
</head>
<body><h1>Bellbird Smoke Storyboard</h1><main>
${cards.join('\n')}
</main></body></html>
''');
  }
}
