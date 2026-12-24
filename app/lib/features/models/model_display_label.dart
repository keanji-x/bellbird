import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import 'model_catalog.dart';
import 'model_identity.dart';

String _catalogDisplayName(ModelCatalogEntry entry, AppStrings s) =>
    entry.isComingSoonMusicPlaceholder ? s.modelCapMusicGen : entry.name;

/// Returns a privacy-safe display label for the active model.
///
/// Official packs resolve against [ModelCatalog.active] for friendly display
/// names. User-imported filenames (`private_files`, `external_files`, or
/// unknown sources) are never surfaced because they may contain personal
/// information.
String safeModelDisplayLabel(EngineStatus status, AppStrings s) =>
    resolveSafeModelDisplayLabel<ModelCatalogEntry>(
      modelSourceKey: status.modelSourceKey,
      modelName: status.modelName,
      catalogEntries: ModelCatalog.active.models,
      entryIdOf: (entry) => entry.id,
      targetFileNamesOf: (entry) => entry.targets.values.map((t) => t.fileName),
      displayNameOf: (entry) => _catalogDisplayName(entry, s),
      localModelFallback: s.modelInfoLocalModelFallback,
    );
