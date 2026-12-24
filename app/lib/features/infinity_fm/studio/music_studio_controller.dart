import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../player/music_radio_models.dart';
import 'fm_station_store.dart';
import 'lyrics_notebook.dart';

/// Manages Infinity FM studio persistence (editable built-in stations, custom
/// FM stations, lyric notebook drafts, and `256f` speed probe records).
///
/// Guarantees:
/// - Single-flight initial load via [ensureLoaded].
/// - Serialized mutations behind a FIFO async write queue so concurrent edits
///   never overwrite each other or drop state.
/// - Atomic rollback of in-memory [FmStationStore] whenever
///   [VoicePlatformBridge.musicSaveStudioJson] returns `false` or throws.
/// - Single-point atomic deletion for lyric drafts (disk write commits before
///   mutating memory).
class MusicStudioController {
  MusicStudioController({
    required this.bridge,
    int Function()? nowMs,
    this._onLoaded,
    this._onRolledBack,
    this._onStationUpdated,
    this._onStationDeleted,
    this._onLyricSaved,
    this._onLyricDeleted,
    this._onBenchmarkCommitted,
  }) : _nowMs = nowMs ?? (() => DateTime.now().millisecondsSinceEpoch);

  final VoicePlatformBridge bridge;
  final int Function() _nowMs;
  final void Function()? _onLoaded;
  final void Function()? _onRolledBack;
  final void Function(FmStation station)? _onStationUpdated;
  final void Function(String deletedId, FmStation fallback)? _onStationDeleted;
  final void Function(LyricDraft draft)? _onLyricSaved;
  final void Function(String deletedId)? _onLyricDeleted;
  final void Function(MusicQualityProbeRecord record, bool persisted)?
  _onBenchmarkCommitted;

  final FmStationStore _store = FmStationStore();
  Future<void>? _loadFuture;
  Future<void> _writeQueue = Future<void>.value();
  bool _loaded = false;
  bool _disposed = false;

  FmStationStore get store => _store;
  bool get isLoaded => _loaded;
  List<FmStation> get stations => _store.stations;
  List<FmStation> get customStations => _store.customStations;
  List<LyricDraft> get allLyrics => _store.allLyrics;
  Map<MusicRenderMode, MusicQualityProbeRecord> get probeRecords =>
      _store.probeRecords;

  FmStation stationById(String id) => _store.stationById(id);
  FmStation? findById(String id) => _store.findById(id);
  LyricDraft? lyricById(String? id) => _store.lyricById(id);

  bool containsStationId(String id) =>
      FmStation.defaultStations.any((d) => d.id == id) ||
      _store.customStations.any((s) => s.id == id);

  /// Loads `music_studio.json` at most once (single-flight), allowing retries
  /// if a previous attempt threw an error.
  Future<void> ensureLoaded() {
    if (_loaded) return Future<void>.value();
    final inflight = _loadFuture;
    if (inflight != null) return inflight;
    final future = () async {
      try {
        final raw = await bridge.musicLoadStudioJson();
        if (_disposed) return;
        _store.loadFromJsonString(raw);
        _loaded = true;
        _onLoaded?.call();
      } catch (_) {
        // Leave _loaded=false only on hard error so later ops can retry.
      } finally {
        _loadFuture = null;
      }
    }();
    _loadFuture = future;
    return future;
  }

  Future<void> loadStudio() => ensureLoaded();

  Future<T> _enqueueMutation<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _writeQueue = _writeQueue.then((_) async {
      try {
        await ensureLoaded();
        completer.complete(await action());
      } catch (e, st) {
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  Future<bool> _persistOrRollback(String previousJson) async {
    bool ok = false;
    try {
      ok = await bridge.musicSaveStudioJson(_store.toJsonString());
    } catch (_) {
      ok = false;
    }
    if (!ok) {
      _store.loadFromJsonString(previousJson);
      if (!_disposed) _onRolledBack?.call();
    }
    return ok;
  }

  /// Creates a custom FM station on a free frequency.
  /// Serialized behind the write queue; rolls back if disk write fails.
  Future<FmStation?> createCustomStation({
    required double frequencyMhz,
    required String name,
    required String caption,
    required int bpm,
    required int paletteIndex,
    String keyscale = 'C minor',
    String timesignature = '4',
    String defaultLyrics = '',
  }) {
    return _enqueueMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _store.toJsonString();
      final station = _store.addCustomStation(
        frequencyMhz: frequencyMhz,
        name: name,
        caption: caption,
        bpm: bpm,
        paletteIndex: paletteIndex,
        keyscale: keyscale,
        timesignature: timesignature,
        defaultLyrics: defaultLyrics,
        nowMs: _nowMs(),
      );
      if (station == null) return null;
      if (!await _persistOrRollback(prevJson)) return null;
      return station;
    });
  }

  /// Saves a user custom FM station inside the serialized write queue.
  /// Only updates in place if [id] currently exists as a live custom station;
  /// deleted/unknown/built-in IDs always receive a brand-new secure ID.
  /// Omitted [keyscale], [timesignature], or [allowsRandomVocals] preserve
  /// the existing station's values on update.
  Future<FmStation?> saveCustomStation({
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
  }) {
    return _enqueueMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _store.toJsonString();
      final station = _store.saveCustomStation(
        id: id,
        frequencyMhz: frequencyMhz,
        name: name,
        caption: caption,
        bpm: bpm,
        paletteIndex: paletteIndex,
        keyscale: keyscale,
        timesignature: timesignature,
        defaultLyrics: defaultLyrics,
        allowsRandomVocals: allowsRandomVocals,
        nowMs: _nowMs(),
      );
      if (station == null) return null;
      if (!await _persistOrRollback(prevJson)) return null;
      if (!_disposed) _onStationUpdated?.call(station);
      return station;
    });
  }

  /// Edits a built-in override or custom FM station and persists atomically.
  Future<FmStation?> saveStationEdit({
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
    return _enqueueMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _store.toJsonString();
      final updated = _store.updateStation(
        id: id,
        frequencyMhz: frequencyMhz,
        customName: customName,
        caption: caption,
        bpm: bpm,
        keyscale: keyscale,
        timesignature: timesignature,
        paletteIndex: paletteIndex,
        defaultLyrics: defaultLyrics,
        allowsRandomVocals: allowsRandomVocals,
      );
      if (updated == null) return null;
      if (!await _persistOrRollback(prevJson)) return null;
      if (!_disposed) _onStationUpdated?.call(updated);
      return updated;
    });
  }

  /// Restores a built-in FM station override back to factory defaults.
  Future<bool> restoreBuiltInStation(String id) {
    return _enqueueMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _store.toJsonString();
      if (!_store.restoreDefault(id)) return false;
      if (!await _persistOrRollback(prevJson)) return false;
      if (!_disposed) _onStationUpdated?.call(_store.stationById(id));
      return true;
    });
  }

  /// Deletes a user custom FM station and notifies with the fallback station.
  Future<bool> deleteCustomStation(String id) {
    return _enqueueMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _store.toJsonString();
      if (!_store.deleteCustomStation(id)) return false;
      if (!await _persistOrRollback(prevJson)) return false;
      if (!_disposed) _onStationDeleted?.call(id, _store.stations.first);
      return true;
    });
  }

  /// Saves a lyric draft into the notebook and persists atomically.
  /// Returns `null` when draft limit is reached or disk write fails.
  Future<LyricDraft?> saveLyricDraft({
    String? id,
    required String title,
    required String rawLyrics,
  }) {
    return _enqueueMutation<LyricDraft?>(() async {
      if (_disposed) return null;
      final prevJson = _store.toJsonString();
      final draft = _store.saveLyricDraft(
        id: id,
        title: title,
        rawLyrics: rawLyrics,
        nowMs: _nowMs(),
      );
      if (draft == null) return null;
      if (!await _persistOrRollback(prevJson)) return null;
      if (!_disposed) _onLyricSaved?.call(draft);
      return draft;
    });
  }

  /// Explicitly toggles whether a user draft or built-in lyric sample may be
  /// sampled into the radio pool and persists atomically.
  Future<bool> setLyricInRadioPool(String id, bool inRadioPool) {
    return _enqueueMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _store.toJsonString();
      if (!_store.setLyricInRadioPool(id, inRadioPool)) return false;
      if (!await _persistOrRollback(prevJson)) return false;
      final updated = _store.lyricById(id);
      if (updated != null && !_disposed) _onLyricSaved?.call(updated);
      return true;
    });
  }

  /// Single-point atomic transaction: persists studio JSON first and mutates
  /// in-memory drafts only after [VoicePlatformBridge.musicSaveStudioJson]
  /// succeeds.
  Future<bool> deleteLyricDraft(String id) {
    return _enqueueMutation<bool>(() async {
      if (_disposed) return false;
      final nextJson = _store.jsonWithoutLyricDraft(id);
      if (nextJson == null) return false;

      bool studioSaved = false;
      try {
        studioSaved = await bridge.musicSaveStudioJson(nextJson);
      } catch (_) {
        studioSaved = false;
      }
      if (!studioSaved) return false;

      _store.deleteLyricDraft(id);
      if (!_disposed) _onLyricDeleted?.call(id);
      return true;
    });
  }

  /// Records and persists a `256f (10.24s)` speed probe result.
  Future<bool> commitBenchmarkRecord(MusicQualityProbeRecord record) {
    return _enqueueMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _store.toJsonString();
      _store.recordProbe(record);
      final ok = await _persistOrRollback(prevJson);
      if (!_disposed) _onBenchmarkCommitted?.call(record, ok);
      return ok;
    });
  }

  void dispose() {
    _disposed = true;
  }
}
