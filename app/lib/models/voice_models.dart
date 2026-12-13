import '../theme/morandi_palettes.dart';

/// A role id identifies a saved preset. A source id identifies the actual speaker.
class VoiceStyle {
  static const baseSpeaker = 'voxcpm_default';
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
}

/// Parsed built-in voice metadata sourced from Rust `voice_list_voices_json()`.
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

  final String voiceId;
  final String rawDisplayName;
  final String title;
  final String genre;
  final String languageTag;
  final String previewText;
  final MorandiPalette palette;
  final VoiceStyle? style;
  String get speakerId => style == null
      ? voiceId
      : style!.source.isEmpty
      ? VoiceStyle.baseSpeaker
      : style!.source;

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
      title: voiceId.startsWith('voxcpm')
          ? parsed.$1.replaceFirst(RegExp(r'\s+默认音色$'), '')
          : parsed.$1,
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

  /// Default Day-1 fallback list for Flutter widget tests / non-Android hosts.
  static List<VoiceItem> fallbackDefaults() => [
    VoiceItem.fromJson(const {
      'voice_id': 'zh_story_warm',
      'display_name': '温润女播音（文学 / 都市）',
      'language_tag': 'zh-CN',
      'preview_text': '那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'zh_narrator_calm',
      'display_name': '沉稳男旁白（悬疑 / 历史）',
      'language_tag': 'zh-CN',
      'preview_text': '夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'zh_youth_clear',
      'display_name': '清朗青年音（玄幻 / 轻小说）',
      'language_tag': 'zh-CN',
      'preview_text': '少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'en_narrator_studio',
      'display_name': 'Studio English Narrator',
      'language_tag': 'en-US',
      'preview_text':
          'Across the quiet harbor, the first morning light touched the sails.',
    }),
  ];
}

/// Curated literary sample passage (or user-authored custom audition text).
class SamplePassage {
  const SamplePassage({
    required this.id,
    required this.title,
    required this.lines,
    this.preferredVoiceId,
    this.isCustom = false,
  });

  final String id;
  final String title;
  final List<String> lines;
  final String? preferredVoiceId;
  final bool isCustom;

  String get fullText => lines.join('\n');

  /// Split user-edited free text cleanly into readable lyric lines.
  factory SamplePassage.custom(String rawText) {
    final cleaned = rawText.trim();
    if (cleaned.isEmpty) {
      return curatedPassages.first;
    }

    final rawLines = cleaned
        .split(RegExp(r'\r?\n'))
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toList();

    final expanded = <String>[];
    for (final line in rawLines) {
      if (line.length <= 18) {
        expanded.add(line);
      } else {
        // Split gently at Chinese/English punctuation for clean vertical reading cadence
        final parts = line.split(RegExp(r'(?<=[，。！？；,.!?;])'));
        var buf = StringBuffer();
        for (final part in parts) {
          final p = part.trim();
          if (p.isEmpty) continue;
          if (buf.length + p.length > 18 && buf.isNotEmpty) {
            expanded.add(buf.toString());
            buf = StringBuffer(p);
          } else {
            buf.write(p);
          }
        }
        if (buf.isNotEmpty) {
          expanded.add(buf.toString());
        }
      }
    }

    return SamplePassage(
      id: 'custom_text',
      title: '自定义试听',
      lines: expanded.isEmpty ? [cleaned] : expanded,
      isCustom: true,
    );
  }

  static const List<SamplePassage> curatedPassages = [
    SamplePassage(
      id: 'autumn_letter',
      title: '秋风旧信',
      preferredVoiceId: 'zh_story_warm',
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
      preferredVoiceId: 'zh_narrator_calm',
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
      preferredVoiceId: 'zh_youth_clear',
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
      preferredVoiceId: 'en_narrator_studio',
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
  ];

  static SamplePassage defaultForVoice(String voiceId) {
    for (final p in curatedPassages) {
      if (p.preferredVoiceId == voiceId) return p;
    }
    return curatedPassages.first;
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
    this.modelName = '',
    this.error,
    this.htpActive,
  });

  final bool ready;
  final String modelName;
  final String? error;

  // Missing on older native bridges. Unknown must not be presented as CPU.
  final bool? htpActive;

  EngineStatus withAcceleration(bool? active) {
    if (!ready || active == null || active == htpActive) return this;
    return EngineStatus(
      ready: ready,
      modelName: modelName,
      error: error,
      htpActive: active,
    );
  }

  factory EngineStatus.fromMap(Map<dynamic, dynamic> map) {
    return EngineStatus(
      ready: map['ready'] == true,
      htpActive: map['htpActive'] as bool?,
      modelName: (map['modelName'] as String?) ?? '',
      error: map['error'] as String?,
    );
  }
}
