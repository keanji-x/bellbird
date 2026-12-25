import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../../core/design/morandi_palettes.dart';
import 'lyrics_notebook.dart';
import '../player/music_radio_models.dart';

/// Persisted real-device speed measurement for one [MusicRenderMode] using the
/// exact `256f (10.24s)` single-window probe (`1 DiT window + 1 Vulkan block`).
@immutable
class MusicQualityProbeRecord {
  const MusicQualityProbeRecord({
    required this.mode,
    required this.elapsedMs,
    required this.rtf,
    required this.testedAtMs,
  });

  final MusicRenderMode mode;
  final int elapsedMs;
  final double rtf;
  final int testedAtMs;

  String get formattedDuration =>
      '~${(elapsedMs / 1000.0).toStringAsFixed(elapsedMs >= 10000 ? 0 : 1)}s';

  String get formattedRtf => '${rtf.toStringAsFixed(2)}×';

  Map<String, Object?> toJson() => <String, Object?>{
    'elapsedMs': elapsedMs,
    'rtf': rtf,
    'testedAtMs': testedAtMs,
  };

  static MusicQualityProbeRecord? fromJson(
    MusicRenderMode mode,
    Map<dynamic, dynamic> map,
  ) {
    final rawElapsed = map['elapsedMs'];
    final rawRtf = map['rtf'];
    final rawTested = map['testedAtMs'];
    if (rawElapsed is! num || !rawElapsed.isFinite || rawElapsed <= 0) {
      return null;
    }
    final elapsedMs = rawElapsed.toInt();
    final rtf = rawRtf is num && rawRtf.isFinite && rawRtf > 0
        ? rawRtf.toDouble()
        : elapsedMs / (kProbeSegmentDurationSecs * 1000.0);
    final testedAtMs = rawTested is num && rawTested.isFinite
        ? rawTested.toInt()
        : 0;
    return MusicQualityProbeRecord(
      mode: mode,
      elapsedMs: elapsedMs,
      rtf: rtf,
      testedAtMs: testedAtMs,
    );
  }
}

/// Unified client-side store for:
/// - 7 editable built-in FM stations + user custom FM stations (`◉`)
/// - Lyric drafts (`LyricDraft`) alongside 3 built-in starter drafts
/// - Per-quality-tier `256f (10.24s)` real-device speed probe records
///
/// Serialized atomically to `filesDir/music_studio.json` (no file paths stored).
class FmStationStore {
  FmStationStore({
    Map<String, FmStation>? builtInOverrides,
    Map<String, int>? builtInRevisionFloors,
    List<FmStation>? customStations,
    List<LyricDraft>? userLyrics,
    Set<String>? builtInLyricsInRadioPool,
    Map<MusicRenderMode, MusicQualityProbeRecord>? probeRecords,
  }) : _builtInOverrides = Map<String, FmStation>.of(builtInOverrides ?? {}),
       _builtInRevisionFloors = Map<String, int>.of(
         builtInRevisionFloors ?? {},
       ),
       _customStations = List<FmStation>.of(customStations ?? const []),
       _userLyrics = List<LyricDraft>.of(userLyrics ?? const []),
       _builtInLyricsInRadioPool = Set<String>.of(
         builtInLyricsInRadioPool ?? _defaultBuiltInPoolIds,
       ),
       _probeRecords = Map<MusicRenderMode, MusicQualityProbeRecord>.of(
         probeRecords ?? {},
       );

  static Set<String> get _defaultBuiltInPoolIds => <String>{
    for (final s in LyricDraft.builtInSamples)
      if (s.inRadioPool) s.id,
  };

  static const int schemaVersion = 1;
  static const int maxCustomStations = 24;
  static const int maxUserLyrics = 64;
  static const double minFrequencyMhz = 88.0;
  static const double maxFrequencyMhz = 108.0;
  static const double frequencyStepMhz = 0.2;
  static final RegExp _safeIdRe = RegExp(r'^[A-Za-z0-9_-]{1,64}$');

  final Map<String, FmStation> _builtInOverrides;
  final Map<String, int> _builtInRevisionFloors;
  final List<FmStation> _customStations;
  final List<LyricDraft> _userLyrics;
  final Set<String> _builtInLyricsInRadioPool;
  final Map<MusicRenderMode, MusicQualityProbeRecord> _probeRecords;

  FmStation _withRevisionFloor(FmStation station) {
    final floor = _builtInRevisionFloors[station.id] ?? 0;
    return floor > station.stationRevision
        ? station.copyWith(stationRevision: floor)
        : station;
  }

  int _bumpBuiltInRevisionFloor(String id, int currentRev) {
    final floor = _builtInRevisionFloors[id] ?? 0;
    final next = (currentRev > floor ? currentRev : floor) + 1;
    _builtInRevisionFloors[id] = next;
    return next;
  }

  static bool _stationAudioChanged(FmStation before, FmStation after) =>
      before.caption != after.caption ||
      before.bpm != after.bpm ||
      before.keyscale != after.keyscale ||
      before.timesignature != after.timesignature ||
      before.allowsRandomVocals != after.allowsRandomVocals;

  static String _normalizeLyricText(String raw) =>
      raw.replaceAll('\r\n', '\n').replaceAll('\r', '\n').trim();

  String _nextCustomStationId() {
    String candidate = generateSecureStudioId('fm_');
    while (_customStations.any((s) => s.id == candidate) ||
        FmStation.defaultStations.any((d) => d.id == candidate)) {
      candidate = generateSecureStudioId('fm_');
    }
    return candidate;
  }

  String _nextLyricDraftId() {
    String candidate = generateSecureStudioId('lyric_');
    while (_userLyrics.any((d) => d.id == candidate) ||
        LyricDraft.builtInSamples.any((s) => s.id == candidate)) {
      candidate = generateSecureStudioId('lyric_');
    }
    return candidate;
  }

  /// Rounds [freqMhz] onto the valid `88.0..108.0` `0.2 MHz` tuning grid.
  static double snapFrequency(double freqMhz) {
    final clamped = freqMhz.clamp(minFrequencyMhz, maxFrequencyMhz);
    final steps = ((clamped - minFrequencyMhz) / frequencyStepMhz).round();
    final snapped = minFrequencyMhz + steps * frequencyStepMhz;
    return double.parse(snapped.toStringAsFixed(1));
  }

  bool get isCustomStationLimitReached =>
      _customStations.length >= maxCustomStations;

  bool get isUserLyricLimitReached => _userLyrics.length >= maxUserLyrics;

  /// All stations (7 built-ins with overrides + user custom stations), sorted
  /// ascending by FM frequency.
  List<FmStation> get stations {
    final merged = <FmStation>[
      for (final def in FmStation.defaultStations)
        _withRevisionFloor(_builtInOverrides[def.id] ?? def),
      ..._customStations,
    ];
    merged.sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
    return List<FmStation>.unmodifiable(merged);
  }

  List<FmStation> get customStations =>
      List<FmStation>.unmodifiable(_customStations);

  /// User drafts first (newest updated first), followed by built-in samples.
  List<LyricDraft> get allLyrics {
    final userSorted = List<LyricDraft>.of(_userLyrics)
      ..sort((a, b) => b.updatedAtMs.compareTo(a.updatedAtMs));
    return List<LyricDraft>.unmodifiable([
      ...userSorted,
      for (final sample in LyricDraft.builtInSamples)
        sample.copyWith(
          inRadioPool: _builtInLyricsInRadioPool.contains(sample.id),
        ),
    ]);
  }

  List<LyricDraft> get userLyrics => List<LyricDraft>.unmodifiable(_userLyrics);

  Map<MusicRenderMode, MusicQualityProbeRecord> get probeRecords =>
      Map<MusicRenderMode, MusicQualityProbeRecord>.unmodifiable(_probeRecords);

  MusicQualityProbeRecord? probeFor(MusicRenderMode mode) =>
      _probeRecords[mode];

  /// Looks up a station by [id], returning `null` if not found (never falls back
  /// to `stations.first` / `FM 88.4`).
  FmStation? findById(String? id) {
    if (id == null || id.isEmpty) return null;
    final builtIn = _builtInOverrides[id];
    if (builtIn != null) return _withRevisionFloor(builtIn);
    for (final custom in _customStations) {
      if (custom.id == id) return custom;
    }
    for (final def in FmStation.defaultStations) {
      if (def.id == id) return _withRevisionFloor(def);
    }
    return null;
  }

  FmStation stationById(String? id) => findById(id) ?? stations.first;

  bool hasBuiltInOverride(String id) => _builtInOverrides.containsKey(id);

  LyricDraft? lyricById(String? id) {
    if (id == null || id.isEmpty) return null;
    for (final draft in _userLyrics) {
      if (draft.id == id) return draft;
    }
    for (final sample in LyricDraft.builtInSamples) {
      if (sample.id == id) {
        return sample.copyWith(
          inRadioPool: _builtInLyricsInRadioPool.contains(sample.id),
        );
      }
    }
    return null;
  }

  bool isFrequencyOccupied(double freqMhz, {String? excludeStationId}) {
    final snapped = snapFrequency(freqMhz);
    for (final s in stations) {
      if (excludeStationId != null && s.id == excludeStationId) continue;
      if ((s.frequencyMhz - snapped).abs() < 0.15) return true;
    }
    return false;
  }

  /// Returns the closest free `0.2 MHz` frequency to [preferredMhz] inside
  /// `88.0..108.0`, avoiding every occupied slot (excluding [excludeStationId]).
  double suggestFreeFrequency(
    double preferredMhz, {
    String? excludeStationId,
  }) {
    final base = snapFrequency(preferredMhz);
    if (!isFrequencyOccupied(base, excludeStationId: excludeStationId)) {
      return base;
    }
    const maxSteps = 100; // (108.0 - 88.0) / 0.2
    for (int delta = 1; delta <= maxSteps; delta++) {
      final up = snapFrequency(base + delta * frequencyStepMhz);
      if (up >= minFrequencyMhz &&
          up <= maxFrequencyMhz &&
          !isFrequencyOccupied(up, excludeStationId: excludeStationId)) {
        return up;
      }
      final down = snapFrequency(base - delta * frequencyStepMhz);
      if (down >= minFrequencyMhz &&
          down <= maxFrequencyMhz &&
          !isFrequencyOccupied(down, excludeStationId: excludeStationId)) {
        return down;
      }
    }
    return base;
  }

  /// Creates a new custom FM station on a free frequency.
  /// Returns `null` if the frequency is occupied, name/caption empty, or cap hit.
  FmStation? addCustomStation({
    required double frequencyMhz,
    required String name,
    required String caption,
    required int bpm,
    required int paletteIndex,
    String keyscale = 'C minor',
    String timesignature = '4',
    String defaultLyrics = '',
    bool allowsRandomVocals = true,
    int? nowMs,
  }) {
    if (isCustomStationLimitReached) return null;
    final cleanName = name.trim();
    final cleanCaption = caption.trim();
    if (cleanName.isEmpty || cleanCaption.isEmpty) return null;
    final snapped = snapFrequency(frequencyMhz);
    if (isFrequencyOccupied(snapped)) return null;
    final id = _nextCustomStationId();
    final station = FmStation(
      id: id,
      frequencyMhz: snapped,
      customName: cleanName.length > 24 ? cleanName.substring(0, 24) : cleanName,
      caption: cleanCaption,
      bpm: bpm.clamp(40, 240),
      keyscale: keyscale.trim().isNotEmpty ? keyscale.trim() : 'C minor',
      timesignature: timesignature.trim().isNotEmpty
          ? timesignature.trim()
          : '4',
      defaultLyrics: defaultLyrics.trim(),
      paletteIndex: paletteIndex.abs() % MorandiPalette.allPalettes.length,
      isBuiltIn: false,
      allowsRandomVocals: allowsRandomVocals,
      stationRevision: 1,
    );
    _customStations.add(station);
    return station;
  }

  /// Creates or updates a user custom FM station.
  /// Updates in place ONLY when [id] currently exists as a live custom station;
  /// any null, built-in, deleted, or unknown [id] is ignored and assigned a
  /// fresh `Random.secure()` ID so stale edits can never resurrect deleted IDs.
  FmStation? saveCustomStation({
    String? id,
    required double frequencyMhz,
    required String name,
    required String caption,
    required int bpm,
    required int paletteIndex,
    String? keyscale,
    String? timesignature,
    String defaultLyrics = '',
    bool? allowsRandomVocals,
    int? nowMs,
  }) {
    final cleanName = name.trim();
    final cleanCaption = caption.trim();
    if (cleanName.isEmpty || cleanCaption.isEmpty) return null;
    final cleanKeyscale = keyscale?.trim() ?? '';
    final cleanTimeSig = timesignature?.trim() ?? '';
    final existingIdx = (id != null && _safeIdRe.hasMatch(id))
        ? _customStations.indexWhere((s) => s.id == id)
        : -1;
    if (existingIdx >= 0) {
      final snapped = snapFrequency(frequencyMhz);
      if (isFrequencyOccupied(snapped, excludeStationId: id)) return null;
      final current = _customStations[existingIdx];
      final candidate = current.copyWith(
        frequencyMhz: snapped,
        customName:
            cleanName.length > 24 ? cleanName.substring(0, 24) : cleanName,
        caption: cleanCaption,
        bpm: bpm.clamp(40, 240),
        keyscale: cleanKeyscale.isNotEmpty ? cleanKeyscale : current.keyscale,
        timesignature:
            cleanTimeSig.isNotEmpty ? cleanTimeSig : current.timesignature,
        paletteIndex: paletteIndex.abs() % MorandiPalette.allPalettes.length,
        defaultLyrics: defaultLyrics.trim(),
        allowsRandomVocals: allowsRandomVocals ?? current.allowsRandomVocals,
      );
      final updated = _stationAudioChanged(current, candidate)
          ? candidate.copyWith(stationRevision: current.stationRevision + 1)
          : candidate;
      _customStations[existingIdx] = updated;
      return updated;
    }
    return addCustomStation(
      frequencyMhz: frequencyMhz,
      name: cleanName,
      caption: cleanCaption,
      bpm: bpm,
      paletteIndex: paletteIndex,
      keyscale: cleanKeyscale.isNotEmpty ? cleanKeyscale : 'C minor',
      timesignature: cleanTimeSig.isNotEmpty ? cleanTimeSig : '4',
      defaultLyrics: defaultLyrics,
      allowsRandomVocals: allowsRandomVocals ?? true,
      nowMs: nowMs,
    );
  }

  /// Updates either a built-in station (persisting an override while keeping
  /// its official frequency) or a live custom station (including moving to a
  /// free frequency). Blank caption preserves a live station's existing caption.
  /// Automatically increments [FmStation.stationRevision] when acoustic fields
  /// (`caption`, `bpm`, `keyscale`, `timesignature`, `allowsRandomVocals`) change.
  /// If [id] is neither a built-in nor a live custom station (e.g. stale edit
  /// for a deleted custom station), delegates to [saveCustomStation] to mint a
  /// fresh `Random.secure()` ID with conflict and limit checks.
  FmStation? updateStation({
    required String id,
    double? frequencyMhz,
    String? customName,
    String? caption,
    int? bpm,
    String? keyscale,
    String? timesignature,
    int? paletteIndex,
    String? defaultLyrics,
    bool? allowsRandomVocals,
  }) {
    String keepCaption(String? next, String existing) {
      if (next == null) return existing;
      final trimmed = next.trim();
      return trimmed.isNotEmpty ? trimmed : existing;
    }

    String keepNonEmpty(String? next, String existing) {
      if (next == null) return existing;
      final trimmed = next.trim();
      return trimmed.isNotEmpty ? trimmed : existing;
    }

    final isDef = FmStation.defaultStations.any((d) => d.id == id);
    if (isDef) {
      final base = stationById(id);
      final cleanName = customName?.trim();
      final candidate = base.copyWith(
        customName: (cleanName != null && cleanName.isNotEmpty)
            ? (cleanName.length > 24 ? cleanName.substring(0, 24) : cleanName)
            : base.customName,
        caption: keepCaption(caption, base.caption),
        bpm: bpm?.clamp(40, 240) ?? base.bpm,
        keyscale: keepNonEmpty(keyscale, base.keyscale),
        timesignature: keepNonEmpty(timesignature, base.timesignature),
        paletteIndex: paletteIndex != null
            ? paletteIndex.abs() % MorandiPalette.allPalettes.length
            : base.paletteIndex,
        defaultLyrics: defaultLyrics != null
            ? defaultLyrics.trim()
            : base.defaultLyrics,
        allowsRandomVocals: allowsRandomVocals ?? base.allowsRandomVocals,
      );
      final updated = _stationAudioChanged(base, candidate)
          ? candidate.copyWith(
              stationRevision: _bumpBuiltInRevisionFloor(
                id,
                base.stationRevision,
              ),
            )
          : _withRevisionFloor(candidate);
      _builtInOverrides[id] = updated;
      return updated;
    }

    final idx = _customStations.indexWhere((s) => s.id == id);
    if (idx < 0) {
      return saveCustomStation(
        frequencyMhz: frequencyMhz ?? suggestFreeFrequency(minFrequencyMhz),
        name: customName ?? '',
        caption: caption ?? '',
        bpm: bpm ?? FmStation.defaultStations.first.bpm,
        keyscale: keyscale?.trim().isNotEmpty == true
            ? keyscale!.trim()
            : 'C minor',
        timesignature: timesignature?.trim().isNotEmpty == true
            ? timesignature!.trim()
            : '4',
        paletteIndex: paletteIndex ?? 0,
        defaultLyrics: defaultLyrics ?? '',
        allowsRandomVocals: allowsRandomVocals,
      );
    }
    final current = _customStations[idx];
    final nextFreq = frequencyMhz != null
        ? snapFrequency(frequencyMhz)
        : current.frequencyMhz;
    if (isFrequencyOccupied(nextFreq, excludeStationId: id)) return null;
    final cleanName = customName?.trim();
    final candidate = current.copyWith(
      frequencyMhz: nextFreq,
      customName: (cleanName != null && cleanName.isNotEmpty)
          ? (cleanName.length > 24 ? cleanName.substring(0, 24) : cleanName)
          : current.customName,
      caption: keepCaption(caption, current.caption),
      bpm: bpm?.clamp(40, 240) ?? current.bpm,
      keyscale: keepNonEmpty(keyscale, current.keyscale),
      timesignature: keepNonEmpty(timesignature, current.timesignature),
      paletteIndex: paletteIndex != null
          ? paletteIndex.abs() % MorandiPalette.allPalettes.length
          : current.paletteIndex,
      defaultLyrics: defaultLyrics != null
          ? defaultLyrics.trim()
          : current.defaultLyrics,
      allowsRandomVocals: allowsRandomVocals ?? current.allowsRandomVocals,
    );
    final updated = _stationAudioChanged(current, candidate)
        ? candidate.copyWith(stationRevision: current.stationRevision + 1)
        : candidate;
    _customStations[idx] = updated;
    return updated;
  }

  /// Restores an edited built-in station back to its official default values
  /// while advancing its monotonic revision floor so future plans never reuse
  /// an earlier `stationRevision` or `planId`.
  bool restoreDefault(String id) {
    final removed = _builtInOverrides.remove(id);
    if (removed == null) return false;
    _bumpBuiltInRevisionFloor(id, removed.stationRevision);
    return true;
  }

  /// Deletes a user-created custom station. Built-in stations cannot be deleted.
  bool deleteCustomStation(String id) {
    final before = _customStations.length;
    _customStations.removeWhere((s) => s.id == id);
    return _customStations.length != before;
  }

  /// Creates or updates a user lyric draft. Never silently evicts older drafts:
  /// returns `null` when inserting a new draft at [maxUserLyrics].
  LyricDraft? saveLyricDraft({
    String? id,
    required String title,
    required String rawLyrics,
    int? nowMs,
  }) {
    final ts = nowMs ?? DateTime.now().millisecondsSinceEpoch;
    final cleanLyrics = rawLyrics.trim();
    if (cleanLyrics.isEmpty) return null;
    final cleanTitle = title.trim().isNotEmpty ? title.trim() : 'Untitled';
    final cappedTitle =
        cleanTitle.length > 40 ? cleanTitle.substring(0, 40) : cleanTitle;
    final existingIdx = (id != null && _safeIdRe.hasMatch(id))
        ? _userLyrics.indexWhere((d) => d.id == id)
        : -1;
    if (existingIdx >= 0) {
      final current = _userLyrics[existingIdx];
      final textChanged =
          _normalizeLyricText(current.rawLyrics) !=
          _normalizeLyricText(cleanLyrics);
      final updated = current.copyWith(
        title: cappedTitle,
        rawLyrics: cleanLyrics,
        updatedAtMs: ts,
        revision: textChanged ? current.revision + 1 : current.revision,
      );
      _userLyrics[existingIdx] = updated;
      return updated;
    }
    if (isUserLyricLimitReached) return null;
    // Never reuse a deleted, unknown, or built-in ID — always mint a fresh
    // 128-bit Random.secure() ID for newly created drafts.
    final newId = _nextLyricDraftId();
    final created = LyricDraft(
      id: newId,
      title: cappedTitle,
      rawLyrics: cleanLyrics,
      isBuiltIn: false,
      updatedAtMs: ts,
      inRadioPool: false,
      revision: 1,
    );
    _userLyrics.insert(0, created);
    return created;
  }

  /// Explicitly toggles whether a user draft or built-in lyric sample may be
  /// sampled into the radio pool. Completely decoupled from pinning/favorites
  /// and never bumps [LyricDraft.revision].
  bool setLyricInRadioPool(String id, bool enabled) {
    final userIdx = _userLyrics.indexWhere((d) => d.id == id);
    if (userIdx >= 0) {
      final current = _userLyrics[userIdx];
      _userLyrics[userIdx] = current.copyWith(inRadioPool: enabled);
      return true;
    }
    final isBuiltInSample = LyricDraft.builtInSamples.any((s) => s.id == id);
    if (!isBuiltInSample) return false;
    if (enabled) {
      _builtInLyricsInRadioPool.add(id);
    } else {
      _builtInLyricsInRadioPool.remove(id);
    }
    return true;
  }

  bool deleteLyricDraft(String id) {
    final before = _userLyrics.length;
    _userLyrics.removeWhere((d) => d.id == id);
    return _userLyrics.length != before;
  }

  void recordProbe(MusicQualityProbeRecord record) {
    _probeRecords[record.mode] = record;
  }

  String _encodeJson({String? excludeLyricId}) {
    return jsonEncode(<String, Object?>{
      'version': schemaVersion,
      'builtInOverrides': <String, Object?>{
        for (final e in _builtInOverrides.entries) e.key: e.value.toJson(),
      },
      if (_builtInRevisionFloors.isNotEmpty)
        'builtInRevisionFloors': <String, Object?>{
          for (final e in _builtInRevisionFloors.entries) e.key: e.value,
        },
      'customStations': [for (final s in _customStations) s.toJson()],
      'lyrics': [
        for (final d in _userLyrics)
          if (d.id != excludeLyricId) d.toJson(),
      ],
      'builtInLyricsInRadioPool':
          _builtInLyricsInRadioPool.toList()..sort(),
      'probes': <String, Object?>{
        for (final e in _probeRecords.entries) e.key.name: e.value.toJson(),
      },
    });
  }

  String toJsonString() => _encodeJson();

  /// Returns serialized JSON with user lyric draft [id] removed without
  /// mutating in-memory state, or `null` if no user draft matches [id].
  String? jsonWithoutLyricDraft(String id) {
    if (!_userLyrics.any((d) => d.id == id)) return null;
    return _encodeJson(excludeLyricId: id);
  }

  /// Hydrates store state from a persisted JSON string. Each entry is parsed
  /// independently so one corrupt record never blocks subsequent valid entries.
  void loadFromJsonString(String? raw) {
    if (raw == null || raw.trim().isEmpty) return;
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map) return;
      _builtInOverrides.clear();
      _builtInRevisionFloors.clear();
      _customStations.clear();
      _userLyrics.clear();
      _builtInLyricsInRadioPool.clear();
      _probeRecords.clear();

      final builtInIds = <String>{
        for (final d in FmStation.defaultStations) d.id,
      };
      final rawFloors = decoded['builtInRevisionFloors'];
      if (rawFloors is Map) {
        for (final entry in rawFloors.entries) {
          final id = entry.key?.toString().trim() ?? '';
          final val = entry.value;
          if (builtInIds.contains(id) &&
              val is num &&
              val.isFinite &&
              val.toInt() >= 1) {
            final currentFloor = _builtInRevisionFloors[id] ?? 0;
            if (val.toInt() > currentFloor) {
              _builtInRevisionFloors[id] = val.toInt();
            }
          }
        }
      }

      final rawOverrides = decoded['builtInOverrides'];
      if (rawOverrides is Map) {
        final seenOverrides = <String>{};
        for (final entry in rawOverrides.entries) {
          try {
            final id = entry.key?.toString().trim() ?? '';
            if (id.isEmpty || !seenOverrides.add(id)) continue;
            final def = FmStation.defaultStations
                .where((d) => d.id == id)
                .firstOrNull;
            final valueMap = entry.value;
            if (def == null || valueMap is! Map) continue;
            final rawInnerId = valueMap['id'];
            if (rawInnerId != null &&
                (rawInnerId is! String || rawInnerId.trim() != id)) {
              continue;
            }
            final parsed = FmStation.fromJson(
              valueMap,
              fallback: def,
              isBuiltIn: true,
            );
            if (parsed != null && parsed.id == id) {
              _builtInOverrides[id] = parsed;
              final currentFloor = _builtInRevisionFloors[id] ?? 0;
              if (parsed.stationRevision > currentFloor) {
                _builtInRevisionFloors[id] = parsed.stationRevision;
              }
            }
          } catch (_) {
            // Skip malformed single override without dropping others.
          }
        }
      }

      final seenStationIds = <String>{
        for (final d in FmStation.defaultStations) d.id,
      };
      final seenFreqs = <double>[
        for (final d in FmStation.defaultStations) d.frequencyMhz,
      ];
      final rawCustom = decoded['customStations'];
      if (rawCustom is List) {
        for (final item in rawCustom) {
          try {
            if (item is! Map) continue;
            final parsed = FmStation.fromJson(item, isBuiltIn: false);
            if (parsed == null ||
                !_safeIdRe.hasMatch(parsed.id) ||
                parsed.caption.trim().isEmpty) {
              continue;
            }
            if (seenStationIds.contains(parsed.id)) continue;
            if (seenFreqs.any((f) => (f - parsed.frequencyMhz).abs() < 0.05)) {
              continue;
            }
            if (_customStations.length >= maxCustomStations) break;
            seenStationIds.add(parsed.id);
            seenFreqs.add(parsed.frequencyMhz);
            _customStations.add(parsed);
          } catch (_) {
            // Skip malformed single station without dropping others.
          }
        }
      }

      final seenLyricIds = <String>{
        for (final s in LyricDraft.builtInSamples) s.id,
      };
      final rawLyrics = decoded['lyrics'];
      if (rawLyrics is List) {
        for (final item in rawLyrics) {
          try {
            if (item is! Map) continue;
            final draft = LyricDraft.fromJson(item);
            if (draft == null || !_safeIdRe.hasMatch(draft.id)) continue;
            if (!seenLyricIds.add(draft.id)) continue;
            if (_userLyrics.length >= maxUserLyrics) break;
            _userLyrics.add(draft);
          } catch (_) {
            // Skip malformed single draft without dropping others.
          }
        }
      }

      final builtInSampleIds = <String>{
        for (final s in LyricDraft.builtInSamples) s.id,
      };
      if (decoded.containsKey('builtInLyricsInRadioPool')) {
        final rawPool = decoded['builtInLyricsInRadioPool'];
        if (rawPool is List) {
          for (final item in rawPool) {
            if (item is String) {
              final clean = item.trim();
              if (builtInSampleIds.contains(clean)) {
                _builtInLyricsInRadioPool.add(clean);
              }
            }
          }
        }
      } else {
        _builtInLyricsInRadioPool.addAll(_defaultBuiltInPoolIds);
      }

      final rawProbes = decoded['probes'];
      if (rawProbes is Map) {
        for (final mode in MusicRenderMode.values) {
          try {
            final entry = rawProbes[mode.name];
            if (entry is! Map) continue;
            final rec = MusicQualityProbeRecord.fromJson(mode, entry);
            if (rec != null) _probeRecords[mode] = rec;
          } catch (_) {
            // Skip malformed single probe record without dropping others.
          }
        }
      }
    } catch (_) {
      // Corrupt studio cache must never block music playback.
    }
  }
}
