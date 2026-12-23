/// Pure-Dart wire playback state enum shared by Infinity FM models, policies,
/// and continuation state machines without pulling in Flutter UI dependencies.
library;

enum MusicPlaybackState {
  idle,
  generating,
  playing,
  paused,
  error;

  static MusicPlaybackState fromWire(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'generating' => MusicPlaybackState.generating,
        'playing' => MusicPlaybackState.playing,
        'paused' => MusicPlaybackState.paused,
        'error' => MusicPlaybackState.error,
        _ => MusicPlaybackState.idle,
      };
}
