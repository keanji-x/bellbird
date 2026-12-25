import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/widgets.dart' show StringCharacters;

import '../design/morandi_palettes.dart';
import 'models/language_registry_gen.dart';

/// Shared role-editor input and storage bounds mirrored in `VoicePreferences` and Rust `style.rs`.
abstract final class RoleLimits {
  static const int maxNameChars = 24;
  static const int maxPromptChars = 64;
  static const int maxCustomRoles = 24;
}

bool _isRolePromptDelimiterOrControl(int cp) =>
    cp == 0x28 || // '('
    cp == 0x29 || // ')'
    cp == 0xFF08 || // '（'
    cp == 0xFF09 || // '）'
    cp == 0x3C || // '<'
    cp == 0x3E || // '>'
    cp == 0x7C || // '|'
    cp <= 0x1F ||
    (cp >= 0x7F && cp <= 0x9F);

// Matches Rust `char::is_whitespace()` (Unicode White_Space) and excludes
// U+FEFF (ZERO WIDTH NO-BREAK SPACE), matching Rust and Kotlin behavior.
bool _isRolePromptWhitespace(int cp) =>
    cp == 0x20 ||
    cp == 0xA0 ||
    cp == 0x1680 ||
    (cp >= 0x2000 && cp <= 0x200A) ||
    cp == 0x2028 ||
    cp == 0x2029 ||
    cp == 0x202F ||
    cp == 0x205F ||
    cp == 0x3000;

/// Normalizes a role prompt by stripping delimiter/control characters,
/// collapsing runs of Unicode whitespace to single ASCII spaces, and
/// truncating to [RoleLimits.maxPromptChars] Unicode code points (matching
/// Rust `sanitize_control_prompt` and Kotlin `sanitizeControlPrompt`,
/// preserving U+FEFF).
String sanitizeRolePrompt(String raw) {
  if (raw.isEmpty) return '';
  final buffer = StringBuffer();
  var codePointsWritten = 0;
  var pendingSpace = false;

  for (final cp in raw.runes) {
    if (_isRolePromptDelimiterOrControl(cp) || _isRolePromptWhitespace(cp)) {
      if (codePointsWritten > 0) {
        pendingSpace = true;
      }
      continue;
    }
    if (pendingSpace) {
      if (codePointsWritten + 1 >= RoleLimits.maxPromptChars) {
        break;
      }
      buffer.writeCharCode(0x20);
      codePointsWritten += 1;
      pendingSpace = false;
    }
    if (codePointsWritten >= RoleLimits.maxPromptChars) {
      break;
    }
    buffer.writeCharCode(cp);
    codePointsWritten += 1;
  }
  return buffer.toString();
}

/// Closed domain model representing the acoustic backing of a saved or built-in
/// role (1:1 conceptual mirror of Kotlin `RoleBacking` in `RoleModels.kt`).
///
/// Encodes delivery-prompt suppression as an exhaustive algebraic invariant:
/// - [DesignedAnchorBacking] has its voice-design description baked into its
///   acoustic anchor, so [effectiveDeliveryPrompt] is unconditionally `null`.
/// - [ClonedAnchorBacking] may carry a distinct delivery prompt separate from
///   its reference speaker.
/// - [TextOnlyStyleBacking] applies a semantic control prompt on top of the
///   engine's base speaker.
/// - [BuiltinDefaultBacking] is neutral synthesis with no control prompt.
sealed class RoleBacking {
  const RoleBacking();

  factory RoleBacking.fromRaw({
    required String source,
    required bool designed,
    required String prompt,
  }) {
    final cleanSource = source.trim();
    final cleanPrompt = sanitizeRolePrompt(prompt);
    if (cleanSource.isEmpty) {
      return cleanPrompt.isEmpty
          ? const BuiltinDefaultBacking()
          : TextOnlyStyleBacking(cleanPrompt);
    }
    return designed
        ? DesignedAnchorBacking(cleanSource, cleanPrompt)
        : ClonedAnchorBacking(
            cleanSource,
            cleanPrompt.isEmpty ? null : cleanPrompt,
          );
  }

  /// Effective delivery prompt to send when not overriding baked anchor rules.
  String? get effectiveDeliveryPrompt => switch (this) {
    BuiltinDefaultBacking() || DesignedAnchorBacking() => null,
    TextOnlyStyleBacking(:final prompt) => prompt,
    ClonedAnchorBacking(:final deliveryPrompt) => deliveryPrompt,
  };

  /// Anchor voice ID for cloned/designed roles, or `null` otherwise.
  String? get anchoredVoiceId => switch (this) {
    BuiltinDefaultBacking() || TextOnlyStyleBacking() => null,
    ClonedAnchorBacking(:final voiceId) ||
    DesignedAnchorBacking(:final voiceId) => voiceId,
  };

  bool get isClonedAnchor => this is ClonedAnchorBacking;
  bool get isDesignedAnchor => this is DesignedAnchorBacking;

  /// Returns `true` only when this backing is a [DesignedAnchorBacking] whose
  /// non-empty baked design prompt equals [sanitizedPrompt].
  bool matchesBakedPrompt(String sanitizedPrompt) => switch (this) {
    DesignedAnchorBacking(:final bakedPrompt) =>
      bakedPrompt.isNotEmpty && bakedPrompt == sanitizedPrompt,
    _ => false,
  };
}

final class BuiltinDefaultBacking extends RoleBacking {
  const BuiltinDefaultBacking();

  @override
  bool operator ==(Object other) => other is BuiltinDefaultBacking;

  @override
  int get hashCode => (BuiltinDefaultBacking).hashCode;

  @override
  String toString() => 'BuiltinDefaultBacking()';
}

final class TextOnlyStyleBacking extends RoleBacking {
  const TextOnlyStyleBacking(this.prompt);

  final String prompt;

  @override
  bool operator ==(Object other) =>
      other is TextOnlyStyleBacking && other.prompt == prompt;

  @override
  int get hashCode => Object.hash(TextOnlyStyleBacking, prompt);

  @override
  String toString() => 'TextOnlyStyleBacking($prompt)';
}

final class ClonedAnchorBacking extends RoleBacking {
  const ClonedAnchorBacking(this.voiceId, this.deliveryPrompt);

  final String voiceId;
  final String? deliveryPrompt;

  @override
  bool operator ==(Object other) =>
      other is ClonedAnchorBacking &&
      other.voiceId == voiceId &&
      other.deliveryPrompt == deliveryPrompt;

  @override
  int get hashCode => Object.hash(ClonedAnchorBacking, voiceId, deliveryPrompt);

  @override
  String toString() => 'ClonedAnchorBacking($voiceId, $deliveryPrompt)';
}

final class DesignedAnchorBacking extends RoleBacking {
  const DesignedAnchorBacking(this.voiceId, this.bakedPrompt);

  final String voiceId;
  final String bakedPrompt;

  @override
  bool operator ==(Object other) =>
      other is DesignedAnchorBacking &&
      other.voiceId == voiceId &&
      other.bakedPrompt == bakedPrompt;

  @override
  int get hashCode => Object.hash(DesignedAnchorBacking, voiceId, bakedPrompt);

  @override
  String toString() => 'DesignedAnchorBacking($voiceId, $bakedPrompt)';
}

/// A role id identifies a saved preset. A source id identifies the actual speaker.
class VoiceStyle {
  const VoiceStyle({
    required this.prompt,
    required this.source,
    required this.custom,
    this.designed = false,
  });
  final String prompt;
  final String source;
  final bool custom;
  final bool designed;

  RoleBacking get backing =>
      RoleBacking.fromRaw(source: source, designed: designed, prompt: prompt);
}

/// Voice or role metadata sourced from the active TTS engine.
class VoiceItem {
  const VoiceItem({
    required this.voiceId,
    required this.rawDisplayName,
    required this.title,
    required this.genre,
    required this.languageTag,
    required this.previewText,
    required this.palette,
    this.style,
  });

  /// Neutral model-agnostic boot/unavailable shell item. Never playable or
  /// selectable as a real voice.
  static const VoiceItem placeholder = VoiceItem(
    voiceId: '',
    rawDisplayName: 'Bellbird',
    title: 'Bellbird',
    genre: '',
    languageTag: 'zh-CN',
    previewText: '',
    palette: MorandiPalette.defaultSurface,
  );

  final String voiceId;
  final String rawDisplayName;
  final String title;
  final String genre;
  final String languageTag;
  final String previewText;
  final MorandiPalette palette;
  final VoiceStyle? style;

  bool get isPlaceholder => voiceId.isEmpty;

  /// Algebraic backing for role presets, or `null` for plain engine voices.
  RoleBacking? get roleBacking => style?.backing;

  /// Actual speaker ID sent to native synthesis. Empty string lets the active
  /// native model resolve its own default speaker without hardcoding a model ID
  /// in Flutter.
  String get speakerId => style == null ? voiceId : style!.source;

  bool get isEnglish => languageTag.toLowerCase().startsWith('en');

  factory VoiceItem.fromJson(Map<String, dynamic> json) {
    final voiceId = (json['voice_id'] as String?) ?? '';
    final rawName = (json['display_name'] as String?) ?? voiceId;
    final lang = (json['language_tag'] as String?) ?? 'zh-CN';
    final preview = (json['preview_text'] as String?) ?? '';

    final parsed = _splitDisplayName(rawName, lang);
    return VoiceItem(
      voiceId: voiceId,
      rawDisplayName: rawName,
      title: parsed.$1.replaceFirst(RegExp(r'\s+默认音色$'), ''),
      genre: parsed.$2,
      languageTag: lang,
      previewText: preview,
      palette: MorandiPalette.forVoiceId(voiceId),
    );
  }

  /// Splits `"温润女播音（文学 / 都市）"` into `("温润女播音", "文学 · 都市")`
  /// without mutating the Rust contract.
  static (String, String) _splitDisplayName(String raw, String lang) {
    final fullWidthIdx = raw.indexOf('（');
    if (fullWidthIdx > 0) {
      final endIdx = raw.lastIndexOf('）');
      final title = raw.substring(0, fullWidthIdx).trim();
      final sub =
          (endIdx > fullWidthIdx
                  ? raw.substring(fullWidthIdx + 1, endIdx)
                  : raw.substring(fullWidthIdx + 1))
              .replaceAll('/', '·')
              .replaceAll(RegExp(r'\s*·\s*'), ' · ')
              .trim();
      return (title, sub);
    }
    final halfWidthIdx = raw.indexOf('(');
    if (halfWidthIdx > 0) {
      final endIdx = raw.lastIndexOf(')');
      final title = raw.substring(0, halfWidthIdx).trim();
      final sub =
          (endIdx > halfWidthIdx
                  ? raw.substring(halfWidthIdx + 1, endIdx)
                  : raw.substring(halfWidthIdx + 1))
              .replaceAll('/', '·')
              .replaceAll(RegExp(r'\s*·\s*'), ' · ')
              .trim();
      return (title, sub);
    }
    final fallbackSub = lang.toLowerCase().startsWith('en')
        ? 'English · Literary'
        : '中文 · 精选';
    return (raw.trim(), fallbackSub);
  }
}

/// Approximate display width of a single grapheme cluster for balanced lyric
/// line wrapping: CJK/fullwidth characters count as 2, others (including Thai
/// consonants with stacked combining vowels/tone marks) count as 1.
int _graphemeVisualWidth(String cluster) {
  if (cluster.isEmpty) return 0;
  final cp = cluster.runes.first;
  if ((cp >= 0x1100 && cp <= 0x115F) ||
      (cp >= 0x2E80 && cp <= 0xA4CF) ||
      (cp >= 0xAC00 && cp <= 0xD7A3) ||
      (cp >= 0xF900 && cp <= 0xFAFF) ||
      (cp >= 0xFE10 && cp <= 0xFE6F) ||
      (cp >= 0xFF00 && cp <= 0xFF60) ||
      (cp >= 0xFFE0 && cp <= 0xFFE6) ||
      (cp >= 0x20000 && cp <= 0x2FFFD) ||
      (cp >= 0x30000 && cp <= 0x3FFFD)) {
    return 2;
  }
  return 1;
}

int _visualWidth(String text) {
  var width = 0;
  for (final cluster in text.characters) {
    width += _graphemeVisualWidth(cluster);
  }
  return width;
}

/// Curated literary sample passage (or user-authored custom audition text).
class SamplePassage {
  const SamplePassage({
    required this.id,
    required this.title,
    required this.lines,
    this.lineSeparators,
    this.joinOpening = false,
    this.isCustom = false,
    this.languageCode = 'zh',
  });

  final String id;
  final String title;
  final List<String> lines;
  /// Optional per-boundary separator after `lines[i]` (`0 <= i < lines.length - 1`).
  /// When null, defaults to `'\n'` (with `joinOpening` turning boundary 0 into `'，'`).
  final List<String>? lineSeparators;
  final bool joinOpening;
  final bool isCustom;
  final String languageCode;

  bool get isEnglish => languageCode == 'en';
  bool get isSpanish => languageCode == 'es';
  bool get isThai => languageCode == 'th';
  bool get hasContent => lines.isNotEmpty;

  String separatorAfter(int index) {
    final seps = lineSeparators;
    if (seps != null) return seps[index];
    return (joinOpening && index == 0) ? '，' : '\n';
  }

  // A comma occupies one UTF-16 unit like the display newline, so line seeks
  // stay aligned while the opening is synthesized as one continuous phrase.
  // Custom wrapped paragraphs use '' (or original whitespace) instead of fake '\n'.
  String get fullText {
    if (lines.isEmpty) return '';
    final buf = StringBuffer(lines.first);
    for (var i = 1; i < lines.length; i++) {
      buf.write(separatorAfter(i - 1));
      buf.write(lines[i]);
    }
    return buf.toString();
  }

  /// Split user-edited free text cleanly into readable lyric lines without
  /// injecting synthetic `\n` breaks into [fullText].
  factory SamplePassage.custom(String rawText, {String title = '自定义试听'}) {
    final cleaned = rawText.trim();
    if (cleaned.isEmpty) {
      return curatedPassages.first;
    }

    final splitLines = cleaned.split(RegExp(r'\r?\n'));
    final rawLines = <String>[];
    final rawLineSeps = <String>[];
    var sawBlankLine = false;
    for (final raw in splitLines) {
      final trimmed = raw.trim();
      if (trimmed.isEmpty) {
        if (rawLines.isNotEmpty) {
          sawBlankLine = true;
        }
        continue;
      }
      if (rawLines.isNotEmpty) {
        rawLineSeps.add(sawBlankLine ? '\n\n' : '\n');
      }
      rawLines.add(trimmed);
      sawBlankLine = false;
    }

    final expanded = <String>[];
    final separators = <String>[];
    void appendLine(String text, {required String sepBefore}) {
      if (expanded.isNotEmpty) {
        separators.add(sepBefore);
      }
      expanded.add(text);
    }

    const maxVisualWidth = 20;
    final clausePattern = RegExp(r'[^，。！？；,.!?;]+[，。！？；,.!?;]*|[，。！？；,.!?;]+');
    final wordPattern = RegExp(r'\S+');

    void wrapUnspacedRun(
      String run, {
      required String initialSep,
      required bool isFirstInRawLine,
      required void Function(String sep) onFirstLineEmitted,
    }) {
      var buf = StringBuffer();
      var bufWidth = 0;
      var firstPiece = true;
      final clusters = run.characters.toList();
      for (var i = 0; i < clusters.length; i++) {
        final cluster = clusters[i];
        final w = _graphemeVisualWidth(cluster);
        final isThaiRepeat = cluster == 'ๆ';
        if (buf.isNotEmpty && !isThaiRepeat && bufWidth + w > maxVisualWidth) {
          appendLine(buf.toString(), sepBefore: firstPiece ? initialSep : '');
          if (firstPiece && isFirstInRawLine) onFirstLineEmitted(initialSep);
          firstPiece = false;
          buf = StringBuffer(cluster);
          bufWidth = w;
        } else {
          buf.write(cluster);
          bufWidth += w;
        }
      }
      if (buf.isNotEmpty) {
        appendLine(buf.toString(), sepBefore: firstPiece ? initialSep : '');
        if (firstPiece && isFirstInRawLine) onFirstLineEmitted(initialSep);
      }
    }

    for (var lineIdx = 0; lineIdx < rawLines.length; lineIdx++) {
      final line = rawLines[lineIdx];
      final lineSep = lineIdx == 0 ? '\n' : rawLineSeps[lineIdx - 1];
      if (_visualWidth(line) <= maxVisualWidth) {
        appendLine(line, sepBefore: lineSep);
        continue;
      }

      // Wrap gently at Chinese/English punctuation first, then whitespace
      // boundaries (for Thai/Latin clauses without commas), and finally
      // grapheme clusters so stacked combining marks are never split.
      final matches = clausePattern.allMatches(line).toList();
      var buf = StringBuffer();
      var bufWidth = 0;
      var pendingWrapSep = '';
      var firstInRawLine = true;

      void flushBuffer() {
        final text = buf.toString();
        if (text.isEmpty) return;
        appendLine(text, sepBefore: firstInRawLine ? lineSep : pendingWrapSep);
        firstInRawLine = false;
        buf = StringBuffer();
        bufWidth = 0;
      }

      void packClause(String clause, String gapBeforeClause) {
        final clauseWidth = _visualWidth(clause);
        final gapWidth = _visualWidth(gapBeforeClause);
        if (buf.isEmpty && clauseWidth <= maxVisualWidth) {
          pendingWrapSep = gapBeforeClause;
          buf.write(clause);
          bufWidth = clauseWidth;
          return;
        }
        if (buf.isNotEmpty && bufWidth + gapWidth + clauseWidth <= maxVisualWidth) {
          buf.write(gapBeforeClause);
          buf.write(clause);
          bufWidth += gapWidth + clauseWidth;
          return;
        }

        // Flush existing buffer if this clause starts a new wrapped segment.
        if (buf.isNotEmpty && clauseWidth <= maxVisualWidth) {
          flushBuffer();
          pendingWrapSep = gapBeforeClause;
          buf.write(clause);
          bufWidth = clauseWidth;
          return;
        }

        // Clause itself exceeds maxVisualWidth: wrap on whitespace boundaries,
        // falling back to grapheme-safe breaks for long unspaced runs (e.g. Thai).
        var cursor = 0;
        var nextSep = gapBeforeClause;
        for (final wm in wordPattern.allMatches(clause)) {
          final rawGap = wm.start > cursor
              ? clause.substring(cursor, wm.start)
              : (cursor == 0 ? nextSep : '');
          final word = wm.group(0)!;
          final wGap = _visualWidth(rawGap);
          final wWord = _visualWidth(word);
          cursor = wm.end;

          if (wWord > maxVisualWidth) {
            flushBuffer();
            wrapUnspacedRun(
              word,
              initialSep: firstInRawLine ? lineSep : rawGap,
              isFirstInRawLine: firstInRawLine,
              onFirstLineEmitted: (_) => firstInRawLine = false,
            );
            firstInRawLine = false;
            pendingWrapSep = '';
            nextSep = '';
            continue;
          }

          if (buf.isNotEmpty && bufWidth + wGap + wWord > maxVisualWidth) {
            flushBuffer();
            pendingWrapSep = rawGap;
            buf.write(word);
            bufWidth = wWord;
          } else {
            if (buf.isNotEmpty) {
              buf.write(rawGap);
              bufWidth += wGap;
            } else {
              pendingWrapSep = rawGap;
            }
            buf.write(word);
            bufWidth += wWord;
          }
          nextSep = '';
        }
      }

      var prevEnd = 0;
      for (final m in matches) {
        final rawSlice = m.group(0)!;
        final leadWsLen = rawSlice.length - rawSlice.trimLeft().length;
        final trimmedRightLen = rawSlice.trimRight().length;
        final exactGap = prevEnd == 0
            ? ''
            : line.substring(prevEnd, m.start + leadWsLen);
        final p = rawSlice.trim();
        prevEnd = m.start + trimmedRightLen;
        if (p.isEmpty) continue;
        packClause(p, exactGap);
      }
      flushBuffer();
    }

    if (expanded.isEmpty) {
      return SamplePassage(
        id: 'custom_text',
        title: title,
        lines: [cleaned],
        lineSeparators: const [],
        isCustom: true,
      );
    }

    return SamplePassage(
      id: 'custom_text',
      title: title,
      lines: expanded,
      lineSeparators: separators,
      isCustom: true,
    );
  }

  static const List<SamplePassage> curatedPassages = [
    SamplePassage(
      id: 'autumn_letter',
      joinOpening: true,
      title: '秋风旧信',
      lines: [
        '窗外的银杏叶又落了一层',
        '十月的风吹过老屋的窗台',
        '像一封迟迟没有寄出的旧信',
        '纸页边角早已微微泛黄',
        '字里行间还留着夏末的余温',
        '我们总以为来日方长',
        '却在转身时走散在人海里',
      ],
    ),
    SamplePassage(
      id: 'rainy_alley',
      title: '夜色青石街',
      lines: [
        '子夜的细雨敲打着旧屋檐',
        '巷口传来一阵沉缓的脚步声',
        '青石板倒映着微弱的微光',
        '远处的灯笼在雨雾里轻轻摇晃',
        '那扇半掩的木门后似乎有人',
        '旧档案里记录着二十年前的夜',
        '所有的线索都指向同一个名字',
      ],
    ),
    SamplePassage(
      id: 'cloud_sword',
      title: '云海剑鸣',
      lines: [
        '清晨的雾气漫过石阶尽头',
        '少年抬起头望向云海深处',
        '风起时松涛在绝壁间回荡',
        '腰间长剑发出一声清越长鸣',
        '山门之外是未曾踏足的江湖',
        '这一程纵使前路千山万水',
        '也要乘风去看一看天涯尽处',
      ],
    ),
    SamplePassage(
      id: 'harbor_dawn',
      title: 'Harbor Dawn',
      languageCode: 'en',
      lines: [
        'Across the quiet harbor at dawn,',
        'the first morning light touched the sails.',
        'A cool salt breeze drifted from the pier,',
        'carrying the distant chime of a bell.',
        'Along the timber deck, old charts lay open,',
        'waiting for a calm tide to turn,',
        'and a new chapter to begin at sea.',
      ],
    ),
    SamplePassage(
      id: 'autumn_express',
      title: 'Autumn Express',
      languageCode: 'en',
      lines: [
        'Outside the window, golden maples drifted past,',
        'as the evening train curved along the ridge.',
        'Raindrops traced quiet silver paths on the glass,',
        'while warm lamplight settled across the aisle.',
        'Somewhere beyond the dark hills ahead,',
        'a small station waited in the mist,',
        'with the kettle already humming on the stove.',
      ],
    ),
    SamplePassage(
      id: 'harbor_dawn_es',
      title: 'Amanecer en el puerto',
      languageCode: 'es',
      lines: [
        'Sobre el puerto en calma al alba,',
        'la primera luz tocaba las velas.',
        'Una brisa salada llegaba del muelle,',
        'con el eco lejano de una campana.',
        'En la cubierta descansaban viejos mapas,',
        'esperando que cambiara la marea',
        'para iniciar un nuevo rumbo en el mar.',
      ],
    ),
    SamplePassage(
      id: 'autumn_express_es',
      title: 'Expreso de otoño',
      languageCode: 'es',
      lines: [
        'Tras la ventana pasaban arces dorados,',
        'mientras el tren bordeaba la colina.',
        'La lluvia trazaba hilos en el cristal,',
        'y una luz cálida llenaba el vagón.',
        'Más allá de los montes oscuros,',
        'una pequeña estación esperaba en la niebla,',
        'con la tetera ya cantando al fuego.',
      ],
    ),
    SamplePassage(
      id: 'harbor_dawn_th',
      title: 'รุ่งอรุณที่ท่าเรือ',
      languageCode: 'th',
      lines: [
        'เหนือท่าเรืออันเงียบสงบยามรุ่งอรุณ',
        'แสงแรกของวันแตะต้องใบเรือสีขาว',
        'สายลมเค็มเย็นพัดโชยมาจากสะพานปลา',
        'พัดพาเสียงระฆังแว่วมาแต่ไกล',
        'บนดาดฟ้าไม้ แผนที่เก่ากางรออยู่',
        'เฝ้ารอให้น้ำทะเลเปลี่ยนทิศอย่างสงบ',
        'และเริ่มต้นบทใหม่กลางผืนน้ำกว้าง',
      ],
    ),
    SamplePassage(
      id: 'autumn_express_th',
      title: 'ขบวนรถไฟสายหมอก',
      languageCode: 'th',
      lines: [
        'นอกหน้าต่าง ใบไม้สีทองปลิวผ่านช้า ๆ',
        'เมื่อรถไฟยามเย็นโค้งเลียบสันเขา',
        'หยดฝนขีดเส้นสีเงินบางเบาบนกระจก',
        'แสงโคมอุ่น ๆ ส่องทั่วทางเดินในตู้รถ',
        'ไกลออกไปเหนือขุนเขาที่มืดครึ้ม',
        'สถานีเล็ก ๆ แห่งหนึ่งรออยู่กลางสายหมอก',
        'พร้อมกาน้ำร้อนที่กำลังส่งเสียงเบา ๆ',
      ],
    ),
  ];

  static SamplePassage get englishDefault =>
      curatedPassages.firstWhere((p) => p.isEnglish);

  static SamplePassage get spanishDefault =>
      curatedPassages.firstWhere((p) => p.isSpanish);

  static SamplePassage get thaiDefault =>
      curatedPassages.firstWhere((p) => p.isThai);

  static SamplePassage defaultForLanguage({
    String? languageCode,
    String? voiceLanguageTag,
  }) {
    final tag = voiceLanguageTag?.toLowerCase();
    if (tag != null && tag.startsWith('en')) return englishDefault;
    if (tag != null && tag.startsWith('es')) return spanishDefault;
    if (tag != null && tag.startsWith('th')) return thaiDefault;
    return switch (languageCode) {
      'es' => spanishDefault,
      'en' => englishDefault,
      'th' => thaiDefault,
      _ => curatedPassages.first,
    };
  }

  /// Splits a short literary registry sample cleanly at clause punctuation
  /// (CJK, Latin, Arabic, Devanagari, Myanmar, Khmer) or word boundaries while
  /// keeping `lines.join(sep)` faithful to the original text.
  static (List<String>, List<String>) _wrapRegistrySample(String sampleText) {
    final text = sampleText.trim();
    if (text.isEmpty) return (const [''], const []);
    final punctBreak = RegExp(
      r'[^，。！？；、,.!?;،؛؟।။។]+[，。！？；、,.!?;،؛؟।။។]+|[^，。！？；、,.!?;،؛؟।။។]+',
    );
    final rawClauses = punctBreak.allMatches(text).toList();
    if (rawClauses.length >= 2) {
      final lines = <String>[];
      final seps = <String>[];
      var prevEnd = 0;
      for (final m in rawClauses) {
        final slice = m.group(0)!;
        final leadWs = slice.length - slice.trimLeft().length;
        final trimRightLen = slice.trimRight().length;
        final clause = slice.trim();
        if (clause.isEmpty) continue;
        if (lines.isNotEmpty) {
          seps.add(text.substring(prevEnd, m.start + leadWs));
        }
        lines.add(clause);
        prevEnd = m.start + trimRightLen;
      }
      if (lines.length >= 2) return (lines, seps);
    }

    // Fall back to balanced word-boundary splitting for single-clause spaced text.
    final wordRe = RegExp(r'\S+');
    final words = wordRe.allMatches(text).toList();
    if (words.length >= 5) {
      final mid = (words.length / 2).ceil();
      final splitBoundary = words[mid].start;
      final prevWordEnd = words[mid - 1].end;
      return (
        [text.substring(0, prevWordEnd), text.substring(splitBoundary)],
        [text.substring(prevWordEnd, splitBoundary)],
      );
    }
    return ([text], const []);
  }

  /// Resolves a preview passage for any TTS reading language code:
  /// - `zh`/`en`/`es`/`th` return curated multi-line passages;
  /// - other registry languages wrap `LanguageRegistryGen.sampleText`;
  /// - unknown future language codes fall back safely without throwing.
  factory SamplePassage.forReadingLanguage(String code) {
    final norm =
        LanguageRegistryGen.canonicalCode(code) ??
        LanguageRegistryGen.primarySubtag(code) ??
        code.trim().toLowerCase();
    switch (norm) {
      case 'zh':
        return curatedPassages.first;
      case 'en':
        return englishDefault;
      case 'es':
        return spanishDefault;
      case 'th':
        return thaiDefault;
    }
    final spec = LanguageRegistryGen.lookup(norm);
    if (spec != null) {
      final (lines, seps) = _wrapRegistrySample(spec.sampleText);
      return SamplePassage(
        id: 'registry_${spec.code}',
        title: spec.endonym,
        lines: lines,
        lineSeparators: seps,
        isCustom: false,
        languageCode: spec.code,
      );
    }
    final safeCode = norm.isEmpty ? 'und' : norm;
    return SamplePassage(
      id: 'unlisted_$safeCode',
      title: safeCode.toUpperCase(),
      lines: const [],
      lineSeparators: const [],
      isCustom: false,
      languageCode: safeCode,
    );
  }

  static List<SamplePassage> curatedForLanguage({
    String? languageCode,
    bool preferEnglish = false,
  }) {
    final resolved = languageCode ?? (preferEnglish ? 'en' : 'zh');
    if (resolved == 'zh') return curatedPassages;
    return [
      ...curatedPassages.where((p) => p.languageCode == resolved),
      ...curatedPassages.where((p) => p.languageCode != resolved),
    ];
  }
}

enum PreviewPhase {
  loading,
  ready,
  queued,
  generating,
  playing,
  failed;

  bool get waiting => this == queued || this == generating;
  bool get active => waiting || this == playing;
}

typedef VoicePlayback = ({
  VoiceItem voice,
  PreviewPhase phase,
  double amplitude,
});

class PreviewPlaybackEvent {
  const PreviewPlaybackEvent({
    required this.requestId,
    this.failed = false,
    this.htpActive,
    required this.playing,
    required this.progress,
    required this.elapsedMs,
    required this.totalMs,
    required this.completed,
    this.amplitude = 0.0,
  });

  final int requestId;
  final bool failed;
  final bool? htpActive;
  final bool playing;
  final double progress;
  final int elapsedMs;
  final int totalMs;
  final bool completed;
  final double amplitude;

  factory PreviewPlaybackEvent.fromMap(Map<dynamic, dynamic> map) {
    return PreviewPlaybackEvent(
      requestId: (map['requestId'] as num?)?.toInt() ?? -1,
      failed: map['failed'] == true,
      htpActive: map['htpActive'] as bool?,
      playing: map['playing'] == true,
      progress: (map['progress'] as num?)?.toDouble() ?? -1.0,
      elapsedMs: (map['elapsedMs'] as num?)?.toInt() ?? -1,
      totalMs: (map['totalMs'] as num?)?.toInt() ?? -1,
      completed: map['completed'] == true,
      amplitude: (map['amplitude'] as num?)?.toDouble() ?? 0.0,
    );
  }
}

class EngineStatus {
  const EngineStatus({
    required this.ready,
    this.engineGeneration = 0,
    this.modelName = '',
    this.modelSourceKey = '',
    this.localFileStamp = '',
    this.error,
    this.htpActive,
    this.supportsStyleControl = false,
    this.supportsVoiceCloning = false,
    this.supportedLanguages = const [],
    this.modality = 'tts',
    this.initState = 'UNKNOWN',
    this.recovery = 'NONE',
  });

  final bool ready;
  final int engineGeneration;
  final String modelName;
  final String modelSourceKey;
  final String localFileStamp;
  final String? error;

  // Unknown must never be presented as CPU.
  final bool? htpActive;
  final bool supportsStyleControl;
  final bool supportsVoiceCloning;
  final List<String> supportedLanguages;
  final String modality;
  final String initState;
  final String recovery;

  bool get isCrashLoopDeferred =>
      recovery == 'CRASH_LOOP' || initState == 'DEFERRED';

  static String _parseModality(Object? raw) {
    if (raw is String) {
      final normalized = raw.trim().toLowerCase();
      if (normalized == 'music' || normalized == 'tts') return normalized;
    }
    return 'tts';
  }

  static List<String> _parseSupportedLanguages(Object? raw) {
    if (raw is! List) return const [];
    return LanguageRegistryGen.normalizeSupportedLanguages(raw);
  }

  EngineStatus withAcceleration(bool? active) {
    if (!ready || active == null || active == htpActive) return this;
    return EngineStatus(
      ready: ready,
      engineGeneration: engineGeneration,
      modelName: modelName,
      modelSourceKey: modelSourceKey,
      localFileStamp: localFileStamp,
      error: error,
      htpActive: active,
      supportsStyleControl: supportsStyleControl,
      supportsVoiceCloning: supportsVoiceCloning,
      supportedLanguages: supportedLanguages,
      modality: modality,
      initState: initState,
      recovery: recovery,
    );
  }

  factory EngineStatus.fromMap(Map<dynamic, dynamic> map) {
    return EngineStatus(
      ready: map['ready'] == true,
      engineGeneration: (map['engineGeneration'] as num?)?.toInt() ?? 0,
      htpActive: map['htpActive'] as bool?,
      modelName: (map['modelName'] as String?) ?? '',
      modelSourceKey: (map['modelSourceKey'] as String?) ?? '',
      localFileStamp: (map['localFileStamp'] as String?)?.trim() ?? '',
      error: map['error'] as String?,
      supportsStyleControl: map['supportsStyleControl'] == true,
      supportsVoiceCloning: map['supportsVoiceCloning'] == true,
      supportedLanguages: _parseSupportedLanguages(map['supportedLanguages']),
      modality: _parseModality(map['modality']),
      initState: (map['initState'] as String?) ?? 'UNKNOWN',
      recovery: (map['recovery'] as String?) ?? 'NONE',
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EngineStatus &&
          other.ready == ready &&
          other.engineGeneration == engineGeneration &&
          other.modelName == modelName &&
          other.modelSourceKey == modelSourceKey &&
          other.localFileStamp == localFileStamp &&
          other.error == error &&
          other.htpActive == htpActive &&
          other.supportsStyleControl == supportsStyleControl &&
          other.supportsVoiceCloning == supportsVoiceCloning &&
          listEquals(other.supportedLanguages, supportedLanguages) &&
          other.modality == modality &&
          other.initState == initState &&
          other.recovery == recovery;

  @override
  int get hashCode => Object.hash(
    ready,
    engineGeneration,
    modelName,
    modelSourceKey,
    localFileStamp,
    error,
    htpActive,
    supportsStyleControl,
    supportsVoiceCloning,
    Object.hashAll(supportedLanguages),
    modality,
    initState,
    recovery,
  );
}
