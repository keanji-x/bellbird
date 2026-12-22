import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'core/l10n/app_strings.dart';
import 'shell/braun_voice_home.dart';
import 'features/voice_studio/role_api.dart';
import 'core/platform/tts_platform_channel.dart';
import 'core/design/morandi_palettes.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge);
  SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(const BellbirdApp());
}

class BellbirdApp extends StatefulWidget {
  const BellbirdApp({super.key, this.bridge, this.roleApi});

  final VoicePlatformBridge? bridge;
  final RoleApi? roleApi;

  @override
  State<BellbirdApp> createState() => _BellbirdAppState();
}

class _BellbirdAppState extends State<BellbirdApp> {
  final AppLanguageController _languageController = AppLanguageController();

  @override
  void dispose() {
    _languageController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AppLanguageScope(
      controller: _languageController,
      child: ListenableBuilder(
        listenable: _languageController,
        builder: (context, _) {
          return MaterialApp(
            title: 'Bellbird',
            debugShowCheckedModeBanner: false,
            locale: _languageController.localeOverride,
            supportedLocales: AppStrings.supportedLocales,
            localizationsDelegates: AppStrings.localizationsDelegates,
            localeListResolutionCallback: AppStrings.resolveLocale,
            theme: ThemeData(
              useMaterial3: true,
              brightness: Brightness.dark,
              colorScheme: ColorScheme.fromSeed(
                seedColor: MorandiPalette.defaultSurface.accent,
                brightness: Brightness.dark,
              ),
              fontFamilyFallback: const [
                'MiSans',
                'Noto Sans CJK SC',
                'Noto Sans Thai',
                'PingFang SC',
                'Roboto',
              ],
            ),
            home: BraunVoiceHome(
              bridge: widget.bridge,
              roleApi: widget.roleApi,
            ),
          );
        },
      ),
    );
  }
}
