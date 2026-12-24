import 'package:material_ui/material_ui.dart';

import '../design/morandi_palettes.dart';
import '../design/player_symbol.dart';
import 'model_capabilities.dart';

/// Slot 1 configuration for the Braun top header (`VoiceHeader`).
class TerminalWorkspaceHeaderConfig {
  const TerminalWorkspaceHeaderConfig({
    this.titleOverride,
    this.eyebrowSuffix,
    this.isMusic = false,
    this.modalitySymbol,
    required this.playing,
    required this.amplitude,
    this.onSelect,
    this.onCreate,
    this.onShare,
    this.onFavorite,
    this.isFavorited = false,
    this.savingFavorite = false,
  });

  final String? titleOverride;
  final String? eyebrowSuffix;
  final bool isMusic;
  final PlayerSymbol? modalitySymbol;
  final bool playing;
  final double amplitude;
  final VoidCallback? onSelect;
  final VoidCallback? onCreate;
  final VoidCallback? onShare;
  final VoidCallback? onFavorite;
  final bool isFavorited;
  final bool savingFavorite;
}

/// 4-slot shell contract rendered by `BraunVoiceHome`:
/// 1. [headerConfig] — top header subtitle/title, modality icon, and tap actions
/// 2. [buildCanvas] — expanded center stage canvas
/// 3. [buildControls] — bottom transport control deck (gated by [showControls])
/// 4. [buildFooter] — bottom status strip / architectural breathing space
abstract class TerminalWorkspace {
  const TerminalWorkspace();

  ModelModality get modality;

  /// Stable stage identity used by `BraunVoiceHome`'s `AnimatedSwitcher` to
  /// cross-fade between boot, TTS, and Music stages without resetting subtrees
  /// inside the same active stage.
  String get stageTransitionKey => modality.name;

  MorandiPalette get targetPalette;
  MorandiPalette get fromPalette;
  String get paletteEpoch;

  /// Whether [buildControls] should be mounted below the center stage canvas.
  bool get showControls => true;

  TerminalWorkspaceHeaderConfig headerConfig(BuildContext context);

  Widget buildCanvas(BuildContext context, MorandiPalette palette);

  Widget buildControls(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
  );

  Widget buildFooter(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
    double maxHeight,
  ) => SizedBox(height: compact ? 12 : maxHeight * 0.076);
}
