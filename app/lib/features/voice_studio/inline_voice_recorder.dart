import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import 'role_api.dart';
import '../../core/design/morandi_palettes.dart';

const int kInlineRecordBarCount = 36;
const int kInlineRecordMinDurationMs = 1000;
const int kInlineRecordDefaultMaxMs = 10000;

enum InlineRecordPhase { idle, starting, recording, cloning }

enum InlineRecordFailure {
  permissionDenied,
  permissionPermanentlyDenied,
  noSpeech,
  recordFailed,
  enrollFailed,
}

typedef InlineRecordEnrolledCallback =
    void Function(String source, VoiceRegion region);

/// Owns the inline microphone capture -> direct enrollment state machine so
/// [RoleEditor] stays focused on form & preview orchestration.
class InlineVoiceRecordingController extends ChangeNotifier {
  InlineVoiceRecordingController({
    required this.api,
    required this.resolveRoleName,
    required this.resolveClipName,
    required this.onEnrolled,
  });

  final RoleApi api;
  final String Function() resolveRoleName;
  final String Function() resolveClipName;
  final InlineRecordEnrolledCallback onEnrolled;

  InlineRecordPhase _phase = InlineRecordPhase.idle;
  int _elapsedMs = 0;
  int _maxDurationMs = kInlineRecordDefaultMaxMs;
  List<double> _levels = const [];
  InlineRecordFailure? _failure;
  int _opToken = 0;
  StreamSubscription<VoiceRecordingEvent>? _sub;
  bool _disposed = false;

  InlineRecordPhase get phase => _phase;
  bool get active => _phase != InlineRecordPhase.idle;
  bool get visible =>
      _phase == InlineRecordPhase.recording ||
      _phase == InlineRecordPhase.cloning;
  bool get canFinish =>
      _phase == InlineRecordPhase.recording &&
      _elapsedMs >= kInlineRecordMinDurationMs;
  int get elapsedMs => _elapsedMs;
  int get maxDurationMs => _maxDurationMs;
  List<double> get levels => _levels;
  InlineRecordFailure? get failure => _failure;
  bool get permissionPermanentlyDenied =>
      _failure == InlineRecordFailure.permissionPermanentlyDenied;

  String? errorMessage(AppStrings s) => switch (_failure) {
    null => null,
    InlineRecordFailure.permissionDenied ||
    InlineRecordFailure.permissionPermanentlyDenied =>
      s.recordingPermissionDeniedError,
    InlineRecordFailure.noSpeech => s.recordingNoSpeechError,
    InlineRecordFailure.recordFailed => s.recordingFailedError,
    InlineRecordFailure.enrollFailed => s.trimEnrollError,
  };

  void clearError() {
    if (_failure == null) return;
    _failure = null;
    _notify();
  }

  void _detachSubscription() {
    final sub = _sub;
    _sub = null;
    if (sub != null) unawaited(sub.cancel());
  }

  void _resetToIdle({InlineRecordFailure? failure}) {
    _detachSubscription();
    _phase = InlineRecordPhase.idle;
    _elapsedMs = 0;
    _levels = const [];
    _failure = failure;
    _notify();
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  Future<void> start() async {
    if (active || _disposed) return;
    final op = ++_opToken;
    _failure = null;
    _elapsedMs = 0;
    _levels = const [];
    _phase = InlineRecordPhase.starting;
    _notify();

    _detachSubscription();
    _sub = api.recordingEvents.listen(
      (event) => _onEvent(op, event),
      onError: (_) {
        if (_disposed || op != _opToken) return;
        if (_phase == InlineRecordPhase.starting ||
            _phase == InlineRecordPhase.recording) {
          _opToken++;
          _resetToIdle(failure: InlineRecordFailure.recordFailed);
        }
      },
    );

    try {
      final maxMs = await api.startRecording();
      if (_disposed || op != _opToken) {
        unawaited(api.cancelRecording());
        return;
      }
      _phase = InlineRecordPhase.recording;
      _maxDurationMs = maxMs;
      _notify();
    } on PlatformException catch (e) {
      if (_disposed || op != _opToken) return;
      final failure = switch (e.code) {
        'PERMISSION_DENIED' => InlineRecordFailure.permissionDenied,
        'PERMISSION_PERMANENTLY_DENIED' =>
          InlineRecordFailure.permissionPermanentlyDenied,
        'CANCELLED' => null,
        _ => InlineRecordFailure.recordFailed,
      };
      _resetToIdle(failure: failure);
    } on Exception {
      if (_disposed || op != _opToken) return;
      _resetToIdle(failure: InlineRecordFailure.recordFailed);
    }
  }

  void _onEvent(int op, VoiceRecordingEvent event) {
    if (_disposed || op != _opToken) return;
    if (_phase != InlineRecordPhase.starting &&
        _phase != InlineRecordPhase.recording) {
      return;
    }
    switch (event.state) {
      case 'cancelled':
        _opToken++;
        _resetToIdle();
        return;
      case 'error':
        _opToken++;
        _resetToIdle(failure: InlineRecordFailure.recordFailed);
        return;
      case 'stopped':
        // Unexpected native stop (e.g. phone call or OS mic privacy switch).
        if (_phase == InlineRecordPhase.recording &&
            event.elapsedMs >= kInlineRecordMinDurationMs) {
          _elapsedMs = event.elapsedMs;
          _maxDurationMs = event.maxDurationMs;
          unawaited(finish());
        } else {
          _opToken++;
          _resetToIdle(failure: InlineRecordFailure.recordFailed);
        }
        return;
    }

    final dbNorm = ((event.rmsDb + 50.0) / 42.0).clamp(0.08, 1.0);
    final level = event.peak > dbNorm ? event.peak.clamp(0.08, 1.0) : dbNorm;
    final next = [..._levels, level];
    if (next.length > kInlineRecordBarCount) {
      next.removeRange(0, next.length - kInlineRecordBarCount);
    }
    _elapsedMs = event.elapsedMs;
    _maxDurationMs = event.maxDurationMs;
    _levels = next;
    _notify();

    if (event.limitReached || event.state == 'limit_reached') {
      unawaited(finish());
    }
  }

  Future<void> finish() async {
    if (_disposed || _phase != InlineRecordPhase.recording) return;
    final op = ++_opToken;
    _detachSubscription();
    final roleName = resolveRoleName();
    final clipName = resolveClipName();
    _phase = InlineRecordPhase.cloning;
    _failure = null;
    _notify();

    ReferenceClip? clip;
    try {
      clip = await api.stopRecording(name: clipName);
      if (_disposed || op != _opToken) {
        if (clip != null) unawaited(api.release(clip));
        return;
      }
      if (clip == null) {
        _resetToIdle(failure: InlineRecordFailure.noSpeech);
        return;
      }
      final region = VoiceRegion(clip, 0, clip.durationMs);
      final source = await api.enroll(region, roleName);
      if (_disposed || op != _opToken) {
        unawaited(api.release(clip));
        return;
      }
      final enrolledClip = clip;
      clip = null;
      _resetToIdle();
      onEnrolled(source, VoiceRegion(enrolledClip, 0, enrolledClip.durationMs));
    } on PlatformException catch (e) {
      if (clip != null) unawaited(api.release(clip));
      if (_disposed || op != _opToken) return;
      final failure = switch (e.code) {
        'NO_SPEECH' => InlineRecordFailure.noSpeech,
        'RECORD_ERROR' => InlineRecordFailure.recordFailed,
        'CANCELLED' => null,
        _ => InlineRecordFailure.enrollFailed,
      };
      _resetToIdle(failure: failure);
    } on Exception {
      if (clip != null) unawaited(api.release(clip));
      if (_disposed || op != _opToken) return;
      _resetToIdle(failure: InlineRecordFailure.enrollFailed);
    }
  }

  Future<void> cancel() async {
    final prev = _phase;
    if (prev == InlineRecordPhase.idle) return;
    _opToken++;
    _resetToIdle();
    if (prev == InlineRecordPhase.recording ||
        prev == InlineRecordPhase.starting) {
      await api.cancelRecording();
    } else if (prev == InlineRecordPhase.cloning) {
      await api.cancel();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    final prev = _phase;
    _opToken++;
    _detachSubscription();
    if (prev == InlineRecordPhase.recording ||
        prev == InlineRecordPhase.starting) {
      unawaited(api.cancelRecording());
    } else if (prev == InlineRecordPhase.cloning) {
      unawaited(api.cancel());
    }
    super.dispose();
  }
}

/// Compact borderless inline microphone recording & cloning card shown directly
/// beneath the role description in [RoleEditor].
class InlineVoiceRecorderCard extends StatelessWidget {
  const InlineVoiceRecorderCard({
    super.key,
    required this.palette,
    required this.cloning,
    required this.elapsedMs,
    required this.maxDurationMs,
    required this.levels,
    required this.onCancel,
    required this.onFinish,
  });

  final MorandiPalette palette;
  final bool cloning;
  final int elapsedMs;
  final int maxDurationMs;
  final List<double> levels;
  final VoidCallback onCancel;
  final VoidCallback? onFinish;

  static String _formatClock(int ms, {bool tenths = false}) {
    final safe = ms.clamp(0, 3600000);
    final minutes = (safe ~/ 60000).toString().padLeft(2, '0');
    final seconds = ((safe ~/ 1000) % 60).toString().padLeft(2, '0');
    if (!tenths) return '$minutes:$seconds';
    final tenth = (safe ~/ 100) % 10;
    return '$minutes:$seconds.$tenth';
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    if (cloning) {
      return Semantics(
        liveRegion: true,
        child: Container(
          key: const Key('inline_cloning_card'),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
          decoration: BoxDecoration(
            color: palette.ink.withValues(alpha: 0.075),
            borderRadius: BorderRadius.circular(16),
          ),
          child: Row(
            children: [
              ExcludeSemantics(
                child: SizedBox.square(
                  dimension: 16,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: palette.accent,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  s.recordingCloningLabel,
                  style: TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.w500,
                    color: palette.ink,
                  ),
                ),
              ),
              TextButton(
                key: const Key('record_clone_cancel'),
                onPressed: onCancel,
                style: TextButton.styleFrom(
                  foregroundColor: palette.ink.withValues(alpha: 0.68),
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                  minimumSize: const Size(0, 36),
                ),
                child: Text(
                  s.cancelAction,
                  style: const TextStyle(fontSize: 13),
                ),
              ),
            ],
          ),
        ),
      );
    }

    final canFinish = onFinish != null;
    return Semantics(
      liveRegion: true,
      child: Container(
        key: const Key('inline_recording_card'),
        padding: const EdgeInsets.fromLTRB(16, 14, 16, 12),
        decoration: BoxDecoration(
          color: palette.ink.withValues(alpha: 0.075),
          borderRadius: BorderRadius.circular(18),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                ExcludeSemantics(
                  child: Container(
                    width: 12,
                    height: 12,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: const Color(0xFFFF7A6B).withValues(alpha: 0.26),
                    ),
                    child: Container(
                      width: 7,
                      height: 7,
                      decoration: const BoxDecoration(
                        shape: BoxShape.circle,
                        color: Color(0xFFFF7A6B),
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Flexible(
                  child: Text(
                    s.recordingInProgressLabel,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: 13.5,
                      fontWeight: FontWeight.w600,
                      color: palette.ink,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Align(
                    alignment: Alignment.centerRight,
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text.rich(
                        TextSpan(
                          children: [
                            TextSpan(
                              text: _formatClock(elapsedMs, tenths: true),
                              style: TextStyle(
                                fontSize: 13.5,
                                fontWeight: FontWeight.w600,
                                color: palette.ink,
                                fontFeatures: const [
                                  FontFeature.tabularFigures(),
                                ],
                              ),
                            ),
                            TextSpan(
                              text: ' / ${_formatClock(maxDurationMs)}',
                              style: TextStyle(
                                fontSize: 12.5,
                                color: palette.ink.withValues(alpha: 0.48),
                                fontFeatures: const [
                                  FontFeature.tabularFigures(),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            ExcludeSemantics(
              child: SizedBox(
                height: 38,
                child: CustomPaint(
                  painter: _LiveBarsPainter(
                    levels: levels,
                    color: palette.accent,
                    idleColor: palette.ink.withValues(alpha: 0.16),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 10),
            Text(
              s.recordingHintLine,
              style: TextStyle(
                fontSize: 12.5,
                height: 1.45,
                color: palette.ink.withValues(alpha: 0.72),
              ),
            ),
            const SizedBox(height: 3),
            Text(
              s.recordingConsentNote,
              style: TextStyle(
                fontSize: 11,
                height: 1.35,
                color: palette.ink.withValues(alpha: 0.44),
              ),
            ),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: Wrap(
                alignment: WrapAlignment.spaceBetween,
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 8,
                runSpacing: 8,
                children: [
                  TextButton(
                    key: const Key('record_cancel'),
                    onPressed: onCancel,
                    style: TextButton.styleFrom(
                      foregroundColor: palette.ink.withValues(alpha: 0.68),
                      padding: const EdgeInsets.symmetric(horizontal: 10),
                      minimumSize: const Size(0, 40),
                    ),
                    child: Text(
                      s.cancelAction,
                      style: const TextStyle(fontSize: 14),
                    ),
                  ),
                  FilledButton.icon(
                    key: const Key('record_finish'),
                    onPressed: onFinish,
                    style: FilledButton.styleFrom(
                      backgroundColor: palette.accent,
                      foregroundColor: palette.surfaceBottom,
                      disabledBackgroundColor: palette.ink.withValues(
                        alpha: 0.10,
                      ),
                      disabledForegroundColor: palette.ink.withValues(
                        alpha: 0.45,
                      ),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 8,
                      ),
                      minimumSize: const Size(0, 40),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                    icon: Icon(
                      canFinish ? Icons.stop_rounded : Icons.mic_rounded,
                      size: 18,
                      color: canFinish
                          ? palette.surfaceBottom
                          : palette.ink.withValues(alpha: 0.45),
                    ),
                    label: Text(
                      canFinish
                          ? s.recordingFinishAndCloneAction
                          : s.recordingMinDurationHint,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w600,
                        color: canFinish
                            ? palette.surfaceBottom
                            : palette.ink.withValues(alpha: 0.45),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _LiveBarsPainter extends CustomPainter {
  const _LiveBarsPainter({
    required this.levels,
    required this.color,
    required this.idleColor,
  });

  final List<double> levels;
  final Color color;
  final Color idleColor;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 2.8;
    final midY = size.height / 2;
    final maxHalf = size.height * 0.45;
    final step = size.width / kInlineRecordBarCount;
    final offset = kInlineRecordBarCount - levels.length;

    for (var i = 0; i < kInlineRecordBarCount; i++) {
      final x = (i + 0.5) * step;
      final levelIndex = i - offset;
      if (levelIndex < 0) {
        paint.color = idleColor;
        canvas.drawLine(Offset(x, midY - 2), Offset(x, midY + 2), paint);
      } else {
        final v = levels[levelIndex].clamp(0.08, 1.0);
        final recency = (i + 1) / kInlineRecordBarCount;
        paint.color = color.withValues(alpha: (0.35 + 0.65 * recency));
        final half = (v * maxHalf).clamp(3.0, maxHalf);
        canvas.drawLine(Offset(x, midY - half), Offset(x, midY + half), paint);
      }
    }
  }

  @override
  bool shouldRepaint(_LiveBarsPainter old) =>
      old.levels != levels || old.color != color || old.idleColor != idleColor;
}
