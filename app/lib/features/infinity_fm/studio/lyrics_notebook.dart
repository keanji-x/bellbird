/// Pure-Dart lyric stationery model, lossless section-tag parser/compiler,
/// and built-in bilingual sample lyric drafts for Infinity FM.
library;

import 'dart:math';

final Random _secureIdRandom = Random.secure();

/// Generates a globally unique, `MusicFavoritesStore.isSafeId`-compatible
/// (`^[A-Za-z0-9_-]{1,64}$`) 128-bit random identifier (`<prefix><32-hex>`).
String generateSecureStudioId(String prefix) {
  final buf = StringBuffer(prefix);
  for (int i = 0; i < 16; i++) {
    buf.write(_secureIdRandom.nextInt(256).toRadixString(16).padLeft(2, '0'));
  }
  return buf.toString();
}

/// Structural section kind represented visually as a left margin line
/// (`intro`/`verse`/`pre-chorus`/`chorus`/`bridge`/`outro`) or dotted divider
/// (`instrumental`).
enum LyricSectionKind {
  intro('intro'),
  verse('verse'),
  preChorus('pre-chorus'),
  chorus('chorus'),
  bridge('bridge'),
  outro('outro'),
  instrumental('instrumental');

  const LyricSectionKind(this.wireTag);

  final String wireTag;

  bool get isVocal => this != LyricSectionKind.instrumental;

  static LyricSectionKind? fromTag(String raw) {
    final normalized = raw.trim().toLowerCase();
    if (normalized == 'prechorus' || normalized == 'pre_chorus') {
      return LyricSectionKind.preChorus;
    }
    for (final kind in LyricSectionKind.values) {
      if (kind.wireTag == normalized) return kind;
    }
    return null;
  }
}

/// One structural paragraph on the lyric stationery paper.
class LyricBlock {
  const LyricBlock({required this.kind, this.text = ''});

  final LyricSectionKind kind;
  final String text;

  LyricBlock copyWith({LyricSectionKind? kind, String? text}) => LyricBlock(
    kind: kind ?? this.kind,
    text: text ?? this.text,
  );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LyricBlock && other.kind == kind && other.text == text;

  @override
  int get hashCode => Object.hash(kind, text);
}

final RegExp _sectionTagLineRe = RegExp(
  r'^\s*\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]\s*$',
  caseSensitive: false,
);
final RegExp _inlineSectionTagRe = RegExp(
  r'\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]',
  caseSensitive: false,
);

/// Parses raw engine lyrics (with line-level or inline `[intro]`/`[verse]`/
/// `[pre-chorus]`/`[chorus]`/`[bridge]`/`[outro]`/`[instrumental]` tags) into
/// clean visual [LyricBlock]s with zero code brackets anywhere in block text.
List<LyricBlock> parseLyricsToBlocks(String raw) {
  final expanded = raw
      .replaceAll('\r\n', '\n')
      .replaceAll('\r', '\n')
      .replaceAllMapped(_inlineSectionTagRe, (m) {
        final canonical =
            LyricSectionKind.fromTag(m.group(1)!)?.wireTag ??
            m.group(1)!.toLowerCase();
        return '\n[$canonical]\n';
      })
      .trim();
  if (expanded.isEmpty) return const [];

  final lines = expanded.split('\n');
  final blocks = <LyricBlock>[];
  LyricSectionKind currentKind = LyricSectionKind.verse;
  final buffer = <String>[];
  bool explicitSectionOpen = false;

  void flush() {
    final body = buffer.join('\n').trim();
    buffer.clear();
    if (body.isNotEmpty) {
      blocks.add(LyricBlock(kind: currentKind, text: body));
    } else if (explicitSectionOpen && currentKind == LyricSectionKind.intro) {
      blocks.add(const LyricBlock(kind: LyricSectionKind.intro));
    }
    explicitSectionOpen = false;
  }

  for (final line in lines) {
    final tagMatch = _sectionTagLineRe.firstMatch(line);
    if (tagMatch != null) {
      flush();
      final kind = LyricSectionKind.fromTag(tagMatch.group(1)!)!;
      if (kind == LyricSectionKind.instrumental) {
        blocks.add(const LyricBlock(kind: LyricSectionKind.instrumental));
        currentKind = LyricSectionKind.verse;
      } else {
        currentKind = kind;
        explicitSectionOpen = true;
      }
      continue;
    }

    if (line.trim().isEmpty) {
      if (buffer.isNotEmpty) {
        flush();
        currentKind = LyricSectionKind.verse;
      } else if (!explicitSectionOpen) {
        currentKind = LyricSectionKind.verse;
      }
      continue;
    }

    buffer.add(line);
  }
  flush();
  return blocks;
}

/// Compiles visual [LyricBlock]s into clean model-ready tagged lyrics.
/// Explicit empty `[intro]` and `[instrumental]` tags are preserved; other
/// empty vocal blocks are omitted so output never carries dangling tags.
String compileBlocksToLyrics(List<LyricBlock> blocks) {
  final sections = <String>[];
  for (final block in blocks) {
    if (block.kind == LyricSectionKind.instrumental) {
      sections.add('[instrumental]');
      continue;
    }
    final body = block.text
        .replaceAll('\r\n', '\n')
        .replaceAll('\r', '\n')
        .trim();
    if (body.isEmpty) {
      if (block.kind == LyricSectionKind.intro) {
        sections.add('[intro]');
      }
      continue;
    }
    sections.add('[${block.kind.wireTag}]\n$body');
  }
  return sections.join('\n\n');
}

/// Strips structural tag lines for compact single-line previews on canvas/lists.
String stripLyricStructureTags(String raw) {
  return parseLyricsToBlocks(raw)
      .where((b) => b.kind.isVocal && b.text.trim().isNotEmpty)
      .map((b) => b.text.trim())
      .join(' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
}

/// A saved or built-in lyric draft inside the Infinity FM notebook.
/// Can be linked to any number of saved favorite audio clips via `lyricId`.
class LyricDraft {
  const LyricDraft({
    required this.id,
    required this.title,
    required this.rawLyrics,
    this.isBuiltIn = false,
    this.updatedAtMs = 0,
    this.inRadioPool = false,
    this.revision = 1,
  });

  final String id;
  final String title;
  final String rawLyrics;
  final bool isBuiltIn;
  final int updatedAtMs;

  /// Explicit privacy-preserving opt-in controlling whether the radio sampler
  /// may randomly pick this lyric draft for background vocal generation.
  /// Always defaults to `false`; decoupled from pinning and favorites.
  final bool inRadioPool;

  /// Monotonic lyric text revision (`>= 1`). Incremented when [rawLyrics]
  /// changes substantively.
  final int revision;

  String get previewLine => stripLyricStructureTags(rawLyrics);

  LyricDraft copyWith({
    String? id,
    String? title,
    String? rawLyrics,
    bool? isBuiltIn,
    int? updatedAtMs,
    bool? inRadioPool,
    int? revision,
  }) => LyricDraft(
    id: id ?? this.id,
    title: title ?? this.title,
    rawLyrics: rawLyrics ?? this.rawLyrics,
    isBuiltIn: isBuiltIn ?? this.isBuiltIn,
    updatedAtMs: updatedAtMs ?? this.updatedAtMs,
    inRadioPool: inRadioPool ?? this.inRadioPool,
    revision: revision ?? this.revision,
  );

  Map<String, Object?> toJson() => <String, Object?>{
    'id': id,
    'title': title,
    'rawLyrics': rawLyrics,
    'updatedAtMs': updatedAtMs,
    'inRadioPool': inRadioPool,
    'revision': revision,
  };

  static LyricDraft? fromJson(Map<dynamic, dynamic> map) {
    final id = (map['id'] as String?)?.trim() ?? '';
    final title = (map['title'] as String?)?.trim() ?? '';
    final raw = (map['rawLyrics'] as String?)?.trim() ?? '';
    if (id.isEmpty || title.isEmpty || raw.isEmpty) return null;
    final rawUpdated = map['updatedAtMs'];
    final updatedAtMs = rawUpdated is num && rawUpdated.isFinite
        ? rawUpdated.toInt()
        : 0;
    final inRadioPool = map['inRadioPool'] == true;
    final rawRevision = map['revision'];
    final revision =
        rawRevision is num && rawRevision.isFinite && rawRevision.toInt() >= 1
            ? rawRevision.toInt()
            : 1;
    return LyricDraft(
      id: id,
      title: title,
      rawLyrics: raw,
      isBuiltIn: false,
      updatedAtMs: updatedAtMs,
      inRadioPool: inRadioPool,
      revision: revision,
    );
  }

  /// Tasteful zero-friction starter drafts shipped with the app.
  /// Public starter samples opt into the radio pool by default so free radio
  /// can play complete background-rendered vocal songs out of the box, while
  /// user-authored drafts still strictly default to `inRadioPool: false`.
  static const List<LyricDraft> builtInSamples = [
    LyricDraft(
      id: 'lyric_builtin_last_train',
      title: '末班车',
      isBuiltIn: true,
      inRadioPool: true,
      rawLyrics:
          '[verse]\n末班车开过微凉的长街\n车窗里亮起淡淡的月色\n\n'
          '[chorus]\n晚风穿过旧街角亮起的窗\n把整座城市的喧嚣轻轻放凉\n耳机里留住这一刻温柔的微光',
    ),
    LyricDraft(
      id: 'lyric_builtin_sea_letter',
      title: '海边来信',
      isBuiltIn: true,
      inRadioPool: true,
      rawLyrics:
          '[verse]\n潮水退去后的白色长堤\n风把未寄出的信折叠在手心\n\n'
          '[chorus]\n听远方灯塔慢慢数着星光\n所有走散的话都顺着海浪回响',
    ),
    LyricDraft(
      id: 'lyric_builtin_twilight_hum',
      title: 'Twilight Hum',
      isBuiltIn: true,
      inRadioPool: true,
      rawLyrics:
          '[verse]\nSoft light falls across the quiet floor\nEvening drifts outside the open door\n\n'
          '[chorus]\nStay a little longer in this amber haze\nLet the vinyl turn through the quiet days',
    ),
  ];

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LyricDraft &&
          other.id == id &&
          other.title == title &&
          other.rawLyrics == rawLyrics &&
          other.isBuiltIn == isBuiltIn &&
          other.updatedAtMs == updatedAtMs &&
          other.inRadioPool == inRadioPool &&
          other.revision == revision;

  @override
  int get hashCode => Object.hash(
    id,
    title,
    rawLyrics,
    isBuiltIn,
    updatedAtMs,
    inRadioPool,
    revision,
  );
}
