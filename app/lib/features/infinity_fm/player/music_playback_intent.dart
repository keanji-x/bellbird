import 'music_prompt_compiler.dart';

/// Mutually exclusive playback intent for [MusicRadioController].
sealed class MusicPlaybackIntent {
  const MusicPlaybackIntent();

  MusicPlaybackMode get mode;
  String? get pinnedLyricId => null;
  String? get queuedNextLyricId => null;
  bool get explicitInstrumental => false;
  bool get continueRadioAfterCurrentTrack => false;
  bool get lockedTrackCompleted => false;
}

/// Free-running endless radio mode (normal or explicitly instrumental).
final class FreeRadioIntent extends MusicPlaybackIntent {
  const FreeRadioIntent._({
    this.queuedNextLyricId,
    this.explicitInstrumental = false,
    this.continueRadioAfterCurrentTrack = false,
  });

  const FreeRadioIntent({
    String? queuedNextLyricId,
    bool continueRadioAfterCurrentTrack = false,
  }) : this._(
         queuedNextLyricId: queuedNextLyricId,
         continueRadioAfterCurrentTrack: continueRadioAfterCurrentTrack,
       );

  const FreeRadioIntent.instrumental({
    bool continueRadioAfterCurrentTrack = false,
  }) : this._(
         explicitInstrumental: true,
         continueRadioAfterCurrentTrack: continueRadioAfterCurrentTrack,
       );

  @override
  MusicPlaybackMode get mode => MusicPlaybackMode.radio;
  @override
  final String? queuedNextLyricId;
  @override
  final bool explicitInstrumental;
  @override
  final bool continueRadioAfterCurrentTrack;

  FreeRadioIntent withQueuedLyric(String? id) => explicitInstrumental
      ? this
      : FreeRadioIntent(
          queuedNextLyricId: id,
          continueRadioAfterCurrentTrack: continueRadioAfterCurrentTrack,
        );

  FreeRadioIntent withoutQueuedLyric() =>
      queuedNextLyricId == null ? this : withQueuedLyric(null);

  FreeRadioIntent withContinueRadio(bool value) =>
      continueRadioAfterCurrentTrack == value
      ? this
      : FreeRadioIntent._(
          queuedNextLyricId: queuedNextLyricId,
          explicitInstrumental: explicitInstrumental,
          continueRadioAfterCurrentTrack: value,
        );
}

/// Single-lyric locked audition mode.
final class LockedLyricIntent extends MusicPlaybackIntent {
  const LockedLyricIntent({required this.lyricId, this.completed = false});

  final String lyricId;
  final bool completed;

  @override
  MusicPlaybackMode get mode => MusicPlaybackMode.lockedOneShot;
  @override
  String get pinnedLyricId => lyricId;
  @override
  bool get lockedTrackCompleted => completed;

  LockedLyricIntent withCompleted(bool value) =>
      completed == value
      ? this
      : LockedLyricIntent(lyricId: lyricId, completed: value);
}

/// Standalone local preview playback (favorite or cached track).
final class LocalPreviewIntent extends MusicPlaybackIntent {
  const LocalPreviewIntent();

  @override
  MusicPlaybackMode get mode => MusicPlaybackMode.localPreview;
}
