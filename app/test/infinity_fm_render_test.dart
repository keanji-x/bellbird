import 'dart:io';
import 'dart:ui' as ui;

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

String get _outDir =>
    Platform.environment['INFINITY_FM_RENDER_OUT_DIR'] ??
    'build/review/infinity_fm';

Future<void> _loadRealFonts() async {
  final regularFile = File(
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
  );
  final boldFile = File('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc');
  if (regularFile.existsSync()) {
    final loader = FontLoader('NotoSansCJK');
    loader.addFont(
      Future.value(ByteData.sublistView(regularFile.readAsBytesSync())),
    );
    if (boldFile.existsSync()) {
      loader.addFont(
        Future.value(ByteData.sublistView(boldFile.readAsBytesSync())),
      );
    }
    await loader.load();
  }
  final iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(rootBundle.load('fonts/MaterialIcons-Regular.otf'));
  await iconLoader.load();
}

Future<void> _savePng(
  WidgetTester tester,
  GlobalKey key,
  String filename,
) async {
  final boundary =
      key.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final image = await tester.runAsync(() => boundary.toImage(pixelRatio: 2.0));
  final bytes = await tester.runAsync(
    () => image!.toByteData(format: ui.ImageByteFormat.png),
  );
  final file = File('$_outDir/$filename');
  file.parent.createSync(recursive: true);
  file.writeAsBytesSync(bytes!.buffer.asUint8List());
  image?.dispose();
}

Widget _phoneFrame(BuildContext context, Widget child) {
  const insets = EdgeInsets.only(top: 42, bottom: 20);
  return MediaQuery(
    data: MediaQuery.of(context).copyWith(padding: insets, viewPadding: insets),
    child: child,
  );
}

EngineStatus _musicStatus() => const EngineStatus(
  ready: true,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
  htpActive: true,
  modality: 'music',
);

void main() {
  final shouldRender = Platform.environment['INFINITY_FM_RENDER'] == '1';

  testWidgets(
    'Render Infinity FM 2x real Flutter screenshots',
    (tester) async {
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      tester.view.physicalSize = const Size(786, 1704); // 393x852 @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });
      await _loadRealFonts();

      // 1. Playing state with prebuffered +30s
      final fakePlaying = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: _musicStatus(),
      );
      final playingKey = GlobalKey();
      await tester.pumpWidget(
        MaterialApp(
          debugShowCheckedModeBanner: false,
          locale: const Locale('zh'),
          supportedLocales: AppStrings.supportedLocales,
          localizationsDelegates: AppStrings.localizationsDelegates,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: (ctx, child) => _phoneFrame(ctx, child!),
          home: RepaintBoundary(
            key: playingKey,
            child: BraunVoiceHome(bridge: fakePlaying),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('music_play_btn')));
      await tester.pump();
      fakePlaying.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.done,
          positionMs: 18000,
          durationMs: 30000,
          bufferedNext: true,
          bufferedMs: 30000,
          amplitude: 0.68,
          segmentId: fakePlaying.musicStartCalls.first.segmentId,
          seed: 1001,
          presetId: 'lofi_piano',
        ),
      );
      await tester.pump(const Duration(milliseconds: 300));
      await _savePng(tester, playingKey, '01_infinity_fm_playing.png');

      // 2. Generating state with 3-step micro-progress
      final fakeGen = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: _musicStatus(),
      );
      final genKey = GlobalKey();
      await tester.pumpWidget(
        MaterialApp(
          debugShowCheckedModeBanner: false,
          locale: const Locale('zh'),
          supportedLocales: AppStrings.supportedLocales,
          localizationsDelegates: AppStrings.localizationsDelegates,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: (ctx, child) => _phoneFrame(ctx, child!),
          home: RepaintBoundary(
            key: genKey,
            child: BraunVoiceHome(bridge: fakeGen),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('music_play_btn')));
      await tester.pump();
      fakeGen.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 4,
          stageTotal: 8,
          positionMs: 0,
          durationMs: 30000,
          segmentId: fakeGen.musicStartCalls.first.segmentId,
          seed: 1001,
          presetId: 'lofi_piano',
        ),
      );
      await tester.pump(const Duration(milliseconds: 300));
      await _savePng(tester, genKey, '02_infinity_fm_generating.png');

      // 3. Side-by-side Tune sheet & Radio Library sheet
      tester.view.physicalSize = const Size(1620, 1704); // 810x852 @ 2x
      final comboKey = GlobalKey();
      await tester.pumpWidget(
        MaterialApp(
          debugShowCheckedModeBanner: false,
          locale: const Locale('zh'),
          supportedLocales: AppStrings.supportedLocales,
          localizationsDelegates: AppStrings.localizationsDelegates,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          home: RepaintBoundary(
            key: comboKey,
            child: Scaffold(
              backgroundColor: MorandiPalette.slateMist.surfaceBottom,
              body: Row(
                children: [
                  Expanded(
                    child: _SheetHost(
                      palette: MorandiPalette.slateMist,
                      builder: (ctx) {
                        showRadioTuneSheet(
                          context: ctx,
                          palette: MorandiPalette.slateMist,
                          currentTune: const MusicTuneConfig(
                            presetId: 'rainy_jazz',
                            customCaption: 'warm smoky Rhodes piano in rain',
                            bpm: 92,
                          ),
                        );
                      },
                    ),
                  ),
                  Container(width: 2, color: Colors.white12),
                  Expanded(
                    child: _SheetHost(
                      palette: MorandiPalette.slateMist,
                      builder: (ctx) {
                        showRadioStationLibrarySheet(
                          context: ctx,
                          palette: MorandiPalette.slateMist,
                          favorites: const [
                            MusicFavorite(
                              id: 'fav_1',
                              title: '雨夜爵士 · 00:30',
                              presetId: 'rainy_jazz',
                              seed: 1042,
                              bpm: 92,
                              caption: 'rainy night jazz trio',
                              durationMs: 30000,
                              sizeBytes: 5760044,
                              createdAtMs: 1700000000000,
                            ),
                          ],
                          lyrics: const [],
                          playingFavoriteId: null,
                          initialTab: 0,
                          onPlayFavorite: (_) {},
                          onDeleteFavorite: (_) async => true,
                          onSelectLyric: (_) {},
                          onSwitchToInstrumental: () {},
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await _savePng(tester, comboKey, '03_radio_tune_and_library.png');
    },
    skip: !shouldRender,
  );
}

class _SheetHost extends StatelessWidget {
  const _SheetHost({required this.palette, required this.builder});

  final MorandiPalette palette;
  final void Function(BuildContext) builder;

  @override
  Widget build(BuildContext context) {
    return Navigator(
      onGenerateRoute: (_) => MaterialPageRoute(
        builder: (innerCtx) => _InnerSheetLauncher(
          palette: palette,
          builder: builder,
        ),
      ),
    );
  }
}

class _InnerSheetLauncher extends StatefulWidget {
  const _InnerSheetLauncher({required this.palette, required this.builder});

  final MorandiPalette palette;
  final void Function(BuildContext) builder;

  @override
  State<_InnerSheetLauncher> createState() => _InnerSheetLauncherState();
}

class _InnerSheetLauncherState extends State<_InnerSheetLauncher> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) widget.builder(context);
    });
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [
            widget.palette.surfaceTop,
            widget.palette.surfaceBottom,
          ],
        ),
      ),
    );
  }
}
