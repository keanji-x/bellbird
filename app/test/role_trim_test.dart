import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/features/voice_studio/role_trim.dart';

import 'fake_roles.dart';

class _SeekableRoles extends FakeRoles {
  @override
  Future<ReferenceClip> seek(ReferenceClip clip, int offsetMs) async =>
      ReferenceClip(
        clip.id + 1,
        clip.name,
        30000,
        List.filled(64, 0.5),
        offsetMs: offsetMs,
        totalMs: clip.totalMs,
      );
}

Widget _wrapTrim({
  required ReferenceClip clip,
  required RoleApi api,
  VoiceRegion? initial,
}) {
  return MaterialApp(
    locale: const Locale('zh', 'CN'),
    theme: ThemeData.light(),
    home: RoleTrim(
      clip: clip,
      initial: initial,
      name: '测试音色',
      api: api,
      palette: MorandiPalette.slateMist,
    ),
  );
}

RangeValues _currentRange(WidgetTester tester) =>
    tester.widget<RangeSlider>(find.byKey(const Key('voice_region'))).values;

void main() {
  testWidgets('defaults selection to 5.0 s on clips longer than 10 s and allows extending to 10 s', (
    tester,
  ) async {
    final clip = ReferenceClip(1, 'long.wav', 15000, List.filled(64, 0.5));
    await tester.pumpWidget(_wrapTrim(clip: clip, api: _SeekableRoles()));
    await tester.pumpAndSettle();

    expect(_currentRange(tester), const RangeValues(0, 5000));

    // Extending end via RangeSlider still allows up to 10.0 s (capped at 10 s, not 5 s).
    final slider = tester.widget<RangeSlider>(
      find.byKey(const Key('voice_region')),
    );
    slider.onChanged!(const RangeValues(0, 10000));
    await tester.pumpAndSettle();
    expect(_currentRange(tester), const RangeValues(0, 10000));

    // Exceeding 10 s slides start forward to preserve the 10 s ceiling.
    slider.onChanged!(const RangeValues(0, 14000));
    await tester.pumpAndSettle();
    expect(_currentRange(tester), const RangeValues(4000, 14000));
  });

  testWidgets('clamps default selection to full length on clips shorter than 5 s', (
    tester,
  ) async {
    final clip = ReferenceClip(1, 'short.wav', 3200, List.filled(32, 0.5));
    await tester.pumpWidget(_wrapTrim(clip: clip, api: _SeekableRoles()));
    await tester.pumpAndSettle();

    expect(_currentRange(tester), const RangeValues(0, 3200));
  });

  testWidgets('preserves explicit initial VoiceRegion up to 10 s max', (
    tester,
  ) async {
    final clip = ReferenceClip(1, 'init.wav', 16000, List.filled(64, 0.5));
    final initial = VoiceRegion(clip, 2000, 9500);
    await tester.pumpWidget(
      _wrapTrim(clip: clip, api: _SeekableRoles(), initial: initial),
    );
    await tester.pumpAndSettle();

    expect(_currentRange(tester), const RangeValues(2000, 9500));
  });

  testWidgets('seeking on a long video resets selection to default 5.0 s', (
    tester,
  ) async {
    final clip = ReferenceClip(
      1,
      'video.mp4',
      30000,
      List.filled(64, 0.5),
      totalMs: 65000,
    );
    await tester.pumpWidget(_wrapTrim(clip: clip, api: _SeekableRoles()));
    await tester.pumpAndSettle();

    // Drag to 8.0 s first so we confirm seek resets back to 5.0 s.
    tester
        .widget<RangeSlider>(find.byKey(const Key('voice_region')))
        .onChanged!(const RangeValues(0, 8000));
    await tester.pumpAndSettle();
    expect(_currentRange(tester), const RangeValues(0, 8000));

    await tester.tap(find.byIcon(Icons.chevron_right));
    await tester.pumpAndSettle();
    expect(_currentRange(tester), const RangeValues(0, 5000));
  });
}
