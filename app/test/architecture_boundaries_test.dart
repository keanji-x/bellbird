import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

bool _isIdentChar(int codeUnit) {
  return (codeUnit >= 0x30 && codeUnit <= 0x39) || // 0-9
      (codeUnit >= 0x41 && codeUnit <= 0x5A) || // A-Z
      (codeUnit >= 0x61 && codeUnit <= 0x7A) || // a-z
      codeUnit == 0x5F || // _
      codeUnit == 0x24; // $
}

bool _isWhitespace(int codeUnit) =>
    codeUnit == 0x20 ||
    codeUnit == 0x09 ||
    codeUnit == 0x0A ||
    codeUnit == 0x0D ||
    codeUnit == 0x0C;

/// Parses a Dart string literal starting at [start] (supports `'`, `"`, `'''`,
/// `"""`, and raw `r`/`R` variants) and returns `(decodedValue, endIndex)`, or
/// `null` if [start] does not begin a string literal.
({String value, int end})? _readStringLiteral(String source, int start) {
  final len = source.length;
  var i = start;
  var isRaw = false;
  if (i < len &&
      (source.codeUnitAt(i) == 0x72 || source.codeUnitAt(i) == 0x52) &&
      i + 1 < len) {
    final next = source.codeUnitAt(i + 1);
    if (next == 0x27 || next == 0x22) {
      isRaw = true;
      i++;
    }
  }
  if (i >= len) return null;
  final quote = source.codeUnitAt(i);
  if (quote != 0x27 && quote != 0x22) return null;

  final isTriple =
      i + 2 < len &&
      source.codeUnitAt(i + 1) == quote &&
      source.codeUnitAt(i + 2) == quote;
  final buf = StringBuffer();
  i += isTriple ? 3 : 1;

  while (i < len) {
    final ch = source.codeUnitAt(i);
    if (!isRaw && ch == 0x5C && i + 1 < len) {
      buf.writeCharCode(source.codeUnitAt(i + 1));
      i += 2;
      continue;
    }
    if (isTriple) {
      if (ch == quote &&
          i + 2 < len &&
          source.codeUnitAt(i + 1) == quote &&
          source.codeUnitAt(i + 2) == quote) {
        return (value: buf.toString(), end: i + 3);
      }
      buf.writeCharCode(ch);
      i++;
      continue;
    }
    if (ch == quote) {
      return (value: buf.toString(), end: i + 1);
    }
    if (ch == 0x0A || ch == 0x0D) {
      return (value: buf.toString(), end: i);
    }
    buf.writeCharCode(ch);
    i++;
  }
  return (value: buf.toString(), end: i);
}

/// Strips `//` line comments and nested `/* ... */` block comments while
/// preserving string literals (including `//` and `/*` inside strings) and
/// newline positions.
String _stripCommentsPreservingStrings(String source) {
  final len = source.length;
  final out = StringBuffer();
  var i = 0;

  while (i < len) {
    final str = _readStringLiteral(source, i);
    if (str != null) {
      out.write(source.substring(i, str.end));
      i = str.end;
      continue;
    }

    final ch = source.codeUnitAt(i);
    if (ch == 0x2F && i + 1 < len) {
      final next = source.codeUnitAt(i + 1);
      if (next == 0x2F) {
        i += 2;
        while (i < len && source.codeUnitAt(i) != 0x0A) {
          i++;
        }
        continue;
      }
      if (next == 0x2A) {
        var depth = 1;
        i += 2;
        while (i < len && depth > 0) {
          final c = source.codeUnitAt(i);
          if (c == 0x0A) {
            out.writeCharCode(0x0A);
            i++;
          } else if (c == 0x2F && i + 1 < len && source.codeUnitAt(i + 1) == 0x2A) {
            depth++;
            i += 2;
          } else if (c == 0x2A && i + 1 < len && source.codeUnitAt(i + 1) == 0x2F) {
            depth--;
            i += 2;
          } else {
            i++;
          }
        }
        out.writeCharCode(0x20);
        continue;
      }
    }

    out.writeCharCode(ch);
    i++;
  }

  return out.toString();
}

/// Strips comments and blanks string literal contents (preserving newlines) so
/// static code guards never false-positive on doc comments or string fixtures.
String _stripCommentsAndStrings(String source) {
  final noComments = _stripCommentsPreservingStrings(source);
  final len = noComments.length;
  final out = StringBuffer();
  var i = 0;

  while (i < len) {
    final str = _readStringLiteral(noComments, i);
    if (str != null) {
      for (var k = i; k < str.end; k++) {
        out.writeCharCode(
          noComments.codeUnitAt(k) == 0x0A ? 0x0A : 0x20,
        );
      }
      i = str.end;
      continue;
    }
    out.writeCharCode(noComments.codeUnitAt(i));
    i++;
  }
  return out.toString();
}

List<String> _findPersistentAnimationViolations({
  required String relPath,
  required String source,
  required Set<String> finiteTickerAllowlist,
}) {
  final stripped = _stripCommentsAndStrings(source);
  final lines = stripped.split('\n');
  final violations = <String>[];

  final forbiddenRules = <(String, RegExp)>[
    ('unbounded .repeat()', RegExp(r'\.\s*repeat\s*\(')),
    ('Timer.periodic', RegExp(r'\bTimer\s*\.\s*periodic\s*\(')),
    (
      'persistent frame callback',
      RegExp(r'\b(?:addPersistentFrameCallback|scheduleFrameCallback)\s*\('),
    ),
    (
      'unconditional shouldRepaint => true',
      RegExp(r'\bshouldRepaint\s*\([^)]*\)\s*=>\s*true\b'),
    ),
  ];

  for (var i = 0; i < lines.length; i++) {
    final line = lines[i];
    for (final (label, re) in forbiddenRules) {
      if (re.hasMatch(line)) {
        violations.add('$relPath:${i + 1}: forbidden $label');
      }
    }
  }

  // Catch multiline `shouldRepaint(...) => true` or `return true;` inside single-line-collapsed check.
  if (RegExp(
    r'\bshouldRepaint\s*\([^)]*\)\s*=>\s*true\b',
    multiLine: true,
    dotAll: true,
  ).hasMatch(stripped)) {
    final alreadyReported = violations.any(
      (v) => v.contains('unconditional shouldRepaint'),
    );
    if (!alreadyReported) {
      violations.add('$relPath: forbidden unconditional shouldRepaint => true');
    }
  }

  if (!finiteTickerAllowlist.contains(relPath)) {
    final tickerRe = RegExp(
      r'\b(?:AnimationController|SingleTickerProviderStateMixin|TickerProviderStateMixin|createTicker)\b',
    );
    for (var i = 0; i < lines.length; i++) {
      if (tickerRe.hasMatch(lines[i])) {
        violations.add(
          '$relPath:${i + 1}: unallowlisted ticker/AnimationController '
          '(PR #259 1.2W raster-drain guard — prefer discrete repaints or '
          'explicitly allowlist verified finite one-shot transitions)',
        );
      }
    }
  }

  return violations;
}

int _skipWs(String source, int index) {
  var i = index;
  while (i < source.length && _isWhitespace(source.codeUnitAt(i))) {
    i++;
  }
  return i;
}

({String value, int end})? _readAdjacentStrings(String source, int start) {
  var i = _skipWs(source, start);
  final first = _readStringLiteral(source, i);
  if (first == null) return null;
  final buf = StringBuffer(first.value);
  i = first.end;
  while (true) {
    final nextStart = _skipWs(source, i);
    final next = _readStringLiteral(source, nextStart);
    if (next == null) break;
    buf.write(next.value);
    i = next.end;
  }
  return (value: buf.toString(), end: i);
}

int _skipBalancedParens(String source, int start) {
  if (start >= source.length || source.codeUnitAt(start) != 0x28) return start;
  var depth = 1;
  var i = start + 1;
  while (i < source.length && depth > 0) {
    final str = _readStringLiteral(source, i);
    if (str != null) {
      i = str.end;
      continue;
    }
    final ch = source.codeUnitAt(i);
    if (ch == 0x28) {
      depth++;
    } else if (ch == 0x29) {
      depth--;
    }
    i++;
  }
  return i;
}

/// Extracts all standard and conditional (`if (...) '...'`) URIs from Dart
/// `import` and `export` directives after stripping comments.
List<String> _extractDirectiveUris(String rawSource) {
  final source = _stripCommentsPreservingStrings(rawSource);
  final len = source.length;
  final uris = <String>[];
  var i = 0;

  while (i < len) {
    final str = _readStringLiteral(source, i);
    if (str != null) {
      i = str.end;
      continue;
    }

    final ch = source.codeUnitAt(i);
    if (_isIdentChar(ch)) {
      final wordStart = i;
      i++;
      while (i < len && _isIdentChar(source.codeUnitAt(i))) {
        i++;
      }
      final word = source.substring(wordStart, i);
      if (word != 'import' && word != 'export') continue;

      // Ignore member accesses such as `foo.import`.
      var prev = wordStart - 1;
      while (prev >= 0 && _isWhitespace(source.codeUnitAt(prev))) {
        prev--;
      }
      if (prev >= 0 && source.codeUnitAt(prev) == 0x2E) continue;

      final primary = _readAdjacentStrings(source, i);
      if (primary == null) continue;
      uris.add(primary.value);
      i = primary.end;

      // Scan remaining directive clauses until terminating `;`.
      while (i < len) {
        i = _skipWs(source, i);
        if (i >= len) break;
        final c = source.codeUnitAt(i);
        if (c == 0x3B) {
          i++;
          break;
        }
        final lit = _readStringLiteral(source, i);
        if (lit != null) {
          i = lit.end;
          continue;
        }
        if (c == 0x28) {
          i = _skipBalancedParens(source, i);
          continue;
        }
        if (_isIdentChar(c)) {
          final kwStart = i;
          i++;
          while (i < len && _isIdentChar(source.codeUnitAt(i))) {
            i++;
          }
          final kw = source.substring(kwStart, i);
          if (kw == 'if') {
            final parenStart = _skipWs(source, i);
            if (parenStart < len && source.codeUnitAt(parenStart) == 0x28) {
              i = _skipBalancedParens(source, parenStart);
              final condUri = _readAdjacentStrings(source, i);
              if (condUri != null) {
                uris.add(condUri.value);
                i = condUri.end;
              }
            }
          }
          continue;
        }
        i++;
      }
      continue;
    }

    i++;
  }

  return uris;
}

/// Resolves a Dart `import`/`export` URI inside `app/lib` to a normalized path
/// relative to `app/lib` (POSIX separators), or `null` for SDK/external packages.
String? _resolveToLibRelative({
  required String libRoot,
  required String sourceAbsPath,
  required String uri,
}) {
  if (uri.startsWith('dart:')) return null;
  if (uri.startsWith('package:bellbird/')) {
    final pkgPath = uri.substring('package:bellbird/'.length);
    return Uri(path: pkgPath).normalizePath().path;
  }
  if (uri.startsWith('package:')) return null;

  final sourceDir = File(sourceAbsPath).parent.uri;
  final resolved = sourceDir.resolve(uri).normalizePath().toFilePath();
  final normalizedLib = Uri.directory(Directory(libRoot).absolute.path)
      .normalizePath()
      .toFilePath();
  final normalizedLibPrefix =
      normalizedLib.endsWith(Platform.pathSeparator)
          ? normalizedLib
          : '$normalizedLib${Platform.pathSeparator}';
  if (!resolved.startsWith(normalizedLibPrefix)) return null;
  return resolved
      .substring(normalizedLibPrefix.length)
      .replaceAll(Platform.pathSeparator, '/');
}

String _resolveLibRoot() {
  final direct = Directory('lib');
  if (direct.existsSync()) return direct.absolute.path;
  final fromRepo = Directory('app/lib');
  if (fromRepo.existsSync()) return fromRepo.absolute.path;
  throw StateError('Cannot locate app/lib directory from ${Directory.current}');
}

List<File> _dartFilesUnder(String dirPath) {
  final dir = Directory(dirPath);
  if (!dir.existsSync()) return const [];
  final files =
      dir
          .listSync(recursive: true, followLinks: false)
          .whereType<File>()
          .where((f) => f.path.endsWith('.dart'))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));
  return files;
}

List<List<String>> _findCycles(Map<String, Set<String>> graph) {
  final cycles = <List<String>>[];
  final visited = <String>{};
  final onStack = <String>{};
  final stack = <String>[];

  void dfs(String node) {
    visited.add(node);
    onStack.add(node);
    stack.add(node);
    final neighbors = (graph[node] ?? const <String>{}).toList()..sort();
    for (final next in neighbors) {
      if (!visited.contains(next)) {
        dfs(next);
      } else if (onStack.contains(next)) {
        final start = stack.indexOf(next);
        cycles.add([...stack.sublist(start), next]);
      }
    }
    stack.removeLast();
    onStack.remove(node);
  }

  final nodes = graph.keys.toList()..sort();
  for (final node in nodes) {
    if (!visited.contains(node)) {
      dfs(node);
    }
  }
  return cycles;
}

void main() {
  final libRoot = _resolveLibRoot();
  final coreFiles = _dartFilesUnder('$libRoot/core');
  final shellFiles = _dartFilesUnder('$libRoot/shell');
  final featureFiles = _dartFilesUnder('$libRoot/features');

  test('Directive parser handles comments, strings, multiline, and conditionals', () {
    const sample = r'''
// import 'commented_line.dart';
/*
  import 'commented_block.dart';
  /* nested import 'nested_comment.dart'; */
  still commented import 'after_nested.dart';
*/
import
  'primary.dart'
  if (dart.library.io) 'io_impl.dart'
  if (dart.library.html) "web_impl.dart"
  as plat;
export 'reexport.dart' show Foo;
import r'raw_dir/raw_file.dart';
const url = 'https://example.com/a/*b*/c';
const fake = "import 'inside_string.dart';";
final ok = helper.import('not_a_directive.dart');
''';
    expect(
      _extractDirectiveUris(sample),
      equals([
        'primary.dart',
        'io_impl.dart',
        'web_impl.dart',
        'reexport.dart',
        'raw_dir/raw_file.dart',
      ]),
    );
  });

  test('Architecture scan roots are non-empty', () {
    expect(coreFiles, isNotEmpty, reason: 'Expected Dart files under core/');
    expect(shellFiles, isNotEmpty, reason: 'Expected Dart files under shell/');
    expect(
      featureFiles,
      isNotEmpty,
      reason: 'Expected Dart files under features/',
    );
  });

  test('Layer 1: core/ never imports or exports shell/ or features/', () {
    expect(coreFiles, isNotEmpty);
    final violations = <String>[];
    for (final file in coreFiles) {
      final relFile = file.absolute.path
          .substring(libRoot.length + 1)
          .replaceAll(Platform.pathSeparator, '/');
      final content = file.readAsStringSync();
      for (final uri in _extractDirectiveUris(content)) {
        final target = _resolveToLibRelative(
          libRoot: libRoot,
          sourceAbsPath: file.absolute.path,
          uri: uri,
        );
        if (target != null &&
            (target.startsWith('shell/') || target.startsWith('features/'))) {
          violations.add('$relFile -> $uri ($target)');
        }
      }
    }
    expect(
      violations,
      isEmpty,
      reason: 'core/ must not depend on shell/ or features/:\n'
          '${violations.join('\n')}',
    );
  });

  test('Layer 2: features/ inter-domain dependency graph is a strict DAG', () {
    expect(featureFiles, isNotEmpty);
    final graph = <String, Set<String>>{};
    final edgesByPair = <String, List<String>>{};

    for (final file in featureFiles) {
      final relFile = file.absolute.path
          .substring(libRoot.length + 1)
          .replaceAll(Platform.pathSeparator, '/');
      final srcParts = relFile.split('/');
      if (srcParts.length < 3) continue;
      final srcDomain = srcParts[1];
      graph.putIfAbsent(srcDomain, () => <String>{});

      final content = file.readAsStringSync();
      for (final uri in _extractDirectiveUris(content)) {
        final target = _resolveToLibRelative(
          libRoot: libRoot,
          sourceAbsPath: file.absolute.path,
          uri: uri,
        );
        if (target == null || !target.startsWith('features/')) continue;
        final dstParts = target.split('/');
        if (dstParts.length < 3) continue;
        final dstDomain = dstParts[1];
        if (dstDomain == srcDomain) continue;

        graph[srcDomain]!.add(dstDomain);
        edgesByPair
            .putIfAbsent('$srcDomain -> $dstDomain', () => <String>[])
            .add('$relFile -> $target');
      }
    }

    final cycles = _findCycles(graph);
    expect(
      cycles,
      isEmpty,
      reason: 'features/ must have 0 circular dependencies. Cycles:\n'
          '${cycles.map((c) => c.join(' -> ')).join('\n')}',
    );
    expect(
      graph['models'] ?? const <String>{},
      isNot(contains('diagnostics')),
      reason: 'features/models must not depend on features/diagnostics:\n'
          '${(edgesByPair['models -> diagnostics'] ?? const []).join('\n')}',
    );
    expect(
      graph['voice_studio'] ?? const <String>{},
      isNot(contains('tts_reading')),
      reason: 'features/voice_studio must not depend on features/tts_reading:\n'
          '${(edgesByPair['voice_studio -> tts_reading'] ?? const []).join('\n')}',
    );
  });

  test(
    'Layer 3: shell/braun_voice_home.dart does not import secondary sheets or codecs',
    () {
      expect(shellFiles, isNotEmpty);
      const forbiddenBasenames = <String>{
        'braun_punch_codec.dart',
        'braun_radio_import_sheet.dart',
        'braun_radio_share_sheet.dart',
        'fm_station_sheets.dart',
        'lyric_stationery_sheet.dart',
        'model_info_sheet.dart',
        'radio_library_sheet.dart',
        'radio_tune_sheet.dart',
        'excerpt_editor_sheet.dart',
        'voice_list_sheet.dart',
        'role_menu.dart',
        'role_editor.dart',
      };

      final shellFile = File('$libRoot/shell/braun_voice_home.dart');
      expect(shellFile.existsSync(), isTrue);

      final violations = <String>[];
      final content = shellFile.readAsStringSync();
      for (final uri in _extractDirectiveUris(content)) {
        final target = _resolveToLibRelative(
          libRoot: libRoot,
          sourceAbsPath: shellFile.absolute.path,
          uri: uri,
        );
        final basename = (target ?? uri).split('/').last;
        if (forbiddenBasenames.contains(basename)) {
          violations.add(uri);
        }
      }
      expect(
        violations,
        isEmpty,
        reason: 'braun_voice_home.dart must delegate secondary sheets/codecs '
            'to coordinators:\n${violations.join('\n')}',
      );
    },
  );

  test('Layer 4: app/lib/ contains zero prosody ghost references', () {
    final violations = <String>[];
    final prosodyRe = RegExp('prosody', caseSensitive: false);
    for (final file in _dartFilesUnder(libRoot)) {
      final relFile = file.absolute.path
          .substring(libRoot.length + 1)
          .replaceAll(Platform.pathSeparator, '/');
      final lines = file.readAsLinesSync();
      for (var i = 0; i < lines.length; i++) {
        if (prosodyRe.hasMatch(lines[i])) {
          violations.add('$relFile:${i + 1}: ${lines[i].trim()}');
        }
      }
    }
    expect(
      violations,
      isEmpty,
      reason: 'app/lib/ must contain zero prosody references:\n'
          '${violations.join('\n')}',
    );
  });

  test('Pure-Dart music continuation seam avoids Flutter and UI models', () {
    final seamFiles = <String>[
      '$libRoot/core/platform/models/music_playback_state.dart',
      '$libRoot/features/infinity_fm/player/music_radio_policy.dart',
      '$libRoot/features/infinity_fm/player/music_continuation_state.dart',
    ];
    final forbidden = RegExp(r'package:flutter|dart:ui|music_radio_models');
    final violations = <String>[];
    for (final path in seamFiles) {
      final file = File(path);
      expect(file.existsSync(), isTrue, reason: 'Missing seam file: $path');
      for (final uri in _extractDirectiveUris(file.readAsStringSync())) {
        if (forbidden.hasMatch(uri)) {
          violations.add('$path -> $uri');
        }
      }
    }
    expect(
      violations,
      isEmpty,
      reason: 'Pure-Dart music seam must stay free of Flutter/UI imports:\n'
          '${violations.join('\n')}',
    );
  });

  test(
    'Power guard detector catches forbidden loops and unallowlisted tickers '
    'while ignoring comments and strings',
    () {
      const cleanSample = '''
/// Strictly zero AnimationController.repeat(), Timer.periodic(), or Ticker.
/* shouldRepaint(old) => true; addPersistentFrameCallback((_) {}); */
const note = 'controller.repeat(); Timer.periodic(d, cb); AnimationController';
class OkPainter {
  bool shouldRepaint(Object old) => false;
}
''';
      expect(
        _findPersistentAnimationViolations(
          relPath: 'features/demo/clean.dart',
          source: cleanSample,
          finiteTickerAllowlist: const {},
        ),
        isEmpty,
      );

      const badSample = '''
class BadWidget {
  late final AnimationController c;
  void start() {
    c.repeat();
    Timer.periodic(const Duration(milliseconds: 16), (_) {});
    SchedulerBinding.instance.addPersistentFrameCallback((_) {});
  }
  bool shouldRepaint(covariant Object old) => true;
}
''';
      final found = _findPersistentAnimationViolations(
        relPath: 'features/demo/bad.dart',
        source: badSample,
        finiteTickerAllowlist: const {},
      );
      expect(found.any((v) => v.contains('unbounded .repeat()')), isTrue);
      expect(found.any((v) => v.contains('Timer.periodic')), isTrue);
      expect(found.any((v) => v.contains('persistent frame callback')), isTrue);
      expect(
        found.any((v) => v.contains('unconditional shouldRepaint')),
        isTrue,
      );
      expect(found.any((v) => v.contains('unallowlisted ticker')), isTrue);
    },
  );

  test(
    'Layer 5: app/lib/ forbids persistent playback animations and unbounded '
    'tickers (PR #259 1.2W raster-drain guard)',
    () {
      // Only verified finite / loading-only transition controllers may hold a Ticker.
      const finiteTickerAllowlist = <String>{
        'shell/braun_voice_home.dart', // PaletteTransitionScope 280ms crossfade
        'features/infinity_fm/player/braun_radio_tune_choreography.dart', // Cold-tuning loading-only 4-act choreography (>=70ms quantized RepaintBoundary, 0fps on play)
      };

      final violations = <String>[];
      for (final file in _dartFilesUnder(libRoot)) {
        final relFile = file.absolute.path
            .substring(libRoot.length + 1)
            .replaceAll(Platform.pathSeparator, '/');
        if (relFile.startsWith('core/l10n/app_localizations')) continue;
        violations.addAll(
          _findPersistentAnimationViolations(
            relPath: relFile,
            source: file.readAsStringSync(),
            finiteTickerAllowlist: finiteTickerAllowlist,
          ),
        );
      }
      expect(
        violations,
        isEmpty,
        reason: 'Persistent animations / unallowlisted tickers can pin '
            '[1.raster] to Prime cores (~1.2-1.5W on Snapdragon 8 Elite, PR #259):\n'
            '${violations.join('\n')}',
      );
    },
  );

  test(
    'app/lib contains zero legacy SheetContainer or duplicate tactile symbols (including comments)',
    () {
      final forbidden = RegExp(
        r'\b(SheetContainer|sheetBg|sheetCardBg|sheetInk|sheetMuted|'
        r'BraunSectionRow|BraunPromptBox|BraunSegmentedDetent|'
        r'braunHairline|kBraunSectionLabel|BraunDetentToggle)\b',
      );
      final violations = <String>[];
      for (final file in _dartFilesUnder(libRoot)) {
        final relFile = file.absolute.path
            .substring(libRoot.length + 1)
            .replaceAll(Platform.pathSeparator, '/');
        final lines = file.readAsLinesSync();
        for (var i = 0; i < lines.length; i++) {
          if (forbidden.hasMatch(lines[i])) {
            violations.add('$relFile:${i + 1}: ${lines[i].trim()}');
          }
        }
      }
      expect(
        violations,
        isEmpty,
        reason: 'Legacy sheet/tactile symbols remain in app/lib:\n'
            '${violations.join('\n')}',
      );
    },
  );

  test(
    'app/test forbids adding new wave/ux_wave/ui_polish/pr-named patch test files',
    () {
      final testRoot = Directory(libRoot).parent.uri.resolve('test').toFilePath();
      final testDir = Directory(testRoot);
      expect(testDir.existsSync(), isTrue);

      // Require a digit after wave/pr so domain names like waveform_render_test,
      // wavelength_test, and preview_phase_test never false-match.
      final legacyPatchName = RegExp(
        r'^(?:wave\d|ux_wave|ui_polish|pr\d)[a-z0-9_]*_test\.dart$',
      );
      // Grandfathered Wave 7 files pending cleanup (exact POSIX relative paths);
      // may only shrink, never grow or exempt nested subdirectories.
      const allowlist = <String>{
        'wave7a_step2b_frontend_test.dart',
        'wave7b_step2b_wiring_test.dart',
        'wave7c_thermal_cooldown_wiring_test.dart',
        'wave7d_ux_polish_closure_test.dart',
        'wave7e_topdown_fixes_test.dart',
        'wave7f_contract_wiring_test.dart',
      };

      bool isViolation(String relPath) {
        final basename = relPath.split('/').last;
        return legacyPatchName.hasMatch(basename) &&
            !allowlist.contains(relPath);
      }

      // Self-test positive and negative regex + relative-path allowlist cases.
      for (final shouldFlag in const [
        'wave6b_stages_test.dart',
        'wave7f_new_test.dart',
        'ux_wave_b_test.dart',
        'ui_polish_pr8_test.dart',
        'pr7_test.dart',
        'pr123_fix_test.dart',
        'sub/wave7a_step2b_frontend_test.dart',
        'nested/pr9_regression_test.dart',
      ]) {
        expect(
          isViolation(shouldFlag),
          isTrue,
          reason: 'Expected guard to reject $shouldFlag',
        );
      }
      for (final shouldPass in const [
        'waveform_render_test.dart',
        'wavelength_test.dart',
        'preview_phase_test.dart',
        'infinity_fm_test.dart',
        'wave7a_step2b_frontend_test.dart',
      ]) {
        expect(
          isViolation(shouldPass),
          isFalse,
          reason: 'Expected guard to allow $shouldPass',
        );
      }

      final unexpected = <String>[];
      for (final file in _dartFilesUnder(testRoot)) {
        final relPath = file.absolute.path
            .substring(testDir.absolute.path.length + 1)
            .replaceAll(Platform.pathSeparator, '/');
        if (isViolation(relPath)) {
          unexpected.add(relPath);
        }
      }
      expect(
        unexpected,
        isEmpty,
        reason: 'Do not add PR/wave-named test files under app/test/. '
            'Add regressions to the owning domain test file instead:\n'
            '${unexpected.join('\n')}',
      );
    },
  );
}
